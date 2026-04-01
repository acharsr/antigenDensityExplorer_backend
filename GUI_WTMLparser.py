#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gate ↔ Sample Mapper GUI (Tkinter, no external deps)

Reads:
- A gates CSV exported like your provided example (export_gates.csv)
- A samples root folder with batch subfolders containing .fcs files
  (batch folders can contain nested subfolders; we scan recursively)

Shows:
- Left: hierarchical gate tree with checkboxes
- Right: hierarchical sample tree (Batch -> files) with checkboxes
- Middle: actions to assign/unassign selected gates to selected samples
- Bottom: assignment view (Batch -> Sample -> Gates)

Exports:
- CSV mapping (one row per (sample, gate))
- JSON session/mapping

Run:
  python gate_sample_mapper_gui.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter import font as tkfont


# -----------------------------
# Data models
# -----------------------------

@dataclass(frozen=True)
class GateRow:
    zid: str
    name: str
    kind: str
    parent_zid: str
    is_root: bool


@dataclass(frozen=True)
class SampleItem:
    batch: str
    file_path: str          # absolute path
    rel_path_in_batch: str  # relative to batch folder
    file_name: str
    marker: str
    clone: str


# -----------------------------
# Gates CSV parsing (supports your format)
# -----------------------------

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())


def read_gates_csv_export(csv_path: str) -> Tuple[Dict[str, GateRow], List[str]]:
    """
    Parse gates CSV like:
      zid,name,kind,xsi_type,parent_zid,...,is_root
    Returns:
      gates_by_zid, root_zids
    """
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Gates CSV not found: {csv_path}")

    raw = p.read_text(encoding="utf-8", errors="replace")
    sample = raw[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample)
    except Exception:
        dialect = csv.excel

    reader = csv.DictReader(raw.splitlines(), dialect=dialect)
    if not reader.fieldnames:
        raise ValueError("Gates CSV has no header row.")

    field_map = { _norm(f): f for f in reader.fieldnames }

    # required-ish columns
    zid_col = field_map.get("zid")
    name_col = field_map.get("name")
    kind_col = field_map.get("kind")
    parent_col = field_map.get("parentzid") or field_map.get("parent_zid") or field_map.get("parent")
    is_root_col = field_map.get("isroot") or field_map.get("is_root")

    if not zid_col or not name_col:
        raise ValueError(
            "Gates CSV must include at least 'zid' and 'name' columns (as in your export)."
        )

    gates: Dict[str, GateRow] = {}
    root_zids: List[str] = []

    for r in reader:
        zid = str((r.get(zid_col) or "")).strip()
        if not zid:
            continue

        name = str((r.get(name_col) or "")).strip() or f"Gate {zid}"
        kind = str((r.get(kind_col) or "")).strip() if kind_col else ""
        parent_zid = str((r.get(parent_col) or "")).strip() if parent_col else ""
        is_root_val = str((r.get(is_root_col) or "")).strip().lower() if is_root_col else ""
        is_root = is_root_val in {"true", "1", "yes", "y"} or (not parent_zid)

        gates[zid] = GateRow(
            zid=zid,
            name=name,
            kind=kind,
            parent_zid=parent_zid,
            is_root=is_root,
        )

    # determine roots
    for zid, g in gates.items():
        if g.is_root:
            root_zids.append(zid)

    # if no explicit roots, pick those whose parent is missing/blank
    if not root_zids:
        for zid, g in gates.items():
            if not g.parent_zid or g.parent_zid not in gates:
                root_zids.append(zid)

    # stable ordering: by name
    root_zids = sorted(set(root_zids), key=lambda z: (gates[z].name.lower(), z))
    return gates, root_zids


def build_gate_children_map(gates: Dict[str, GateRow]) -> Dict[str, List[str]]:
    children: Dict[str, List[str]] = {}
    for zid, g in gates.items():
        parent = g.parent_zid.strip()
        if not parent:
            continue
        children.setdefault(parent, []).append(zid)

    for pzid in list(children.keys()):
        children[pzid].sort(key=lambda z: (gates.get(z).name.lower() if gates.get(z) else "", z))
    return children


def compute_gate_path(zid: str, gates: Dict[str, GateRow], _cache: Dict[str, str]) -> str:
    if zid in _cache:
        return _cache[zid]
    g = gates.get(zid)
    if not g:
        _cache[zid] = zid
        return _cache[zid]
    if not g.parent_zid or g.parent_zid not in gates or g.is_root:
        _cache[zid] = g.name
        return _cache[zid]
    parent_path = compute_gate_path(g.parent_zid, gates, _cache)
    _cache[zid] = f"{parent_path}/{g.name}"
    return _cache[zid]


def parse_wtml_to_gates_csv(wtml_path: str, out_csv: str, *, max_gates: int = 20000) -> Dict[str, Any]:
    """
    Parse a WTML file and write a gates CSV that this GUI can load.
    Returns a small summary dict.
    """
    try:
        # Local import so GUI can still open even if parser deps are missing.
        from wtml_fcs_extract import WTMLExtractor
    except Exception as e:
        raise RuntimeError(f"Failed to import WTML parser backend: {e}")

    wx = WTMLExtractor(wtml_path)
    wx.parse()
    root_zid, nodes = wx.extract_gate_graph(max_gates=max_gates)

    rows: List[Dict[str, Any]] = []
    for zid, n in nodes.items():
        rows.append(
            {
                "zid": zid,
                "name": n.name,
                "kind": n.kind,
                "xsi_type": n.xsi_type or "",
                "parent_zid": n.parent_zid or "",
                "n_children": len(n.children_zids),
                "data_indices": ",".join(str(x) for x in n.data_indices),
                "is_root": "true" if zid == root_zid else "false",
            }
        )

    rows.sort(key=lambda r: (r["is_root"] != "true", str(r["name"]).lower(), str(r["zid"])))

    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", newline="", encoding="utf-8") as f:
        cols = list(rows[0].keys()) if rows else ["zid", "name", "kind", "xsi_type", "parent_zid", "n_children", "data_indices", "is_root"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Write sidecar JSON with richer parsed gate metadata for downstream use/debug.
    out_json = out_p.with_suffix(".json")
    nodes_json: Dict[str, Dict[str, Any]] = {}
    for zid, n in nodes.items():
        nodes_json[zid] = {
            "zid": n.zid,
            "name": n.name,
            "xsi_type": n.xsi_type,
            "kind": n.kind,
            "parent_zid": n.parent_zid,
            "children_zids": list(n.children_zids),
            "data_indices": list(n.data_indices),
            "fcs_channels": list(n.fcs_channels),
            "axis_scales": list(n.axis_scales),
            "xr_value": n.xr_value,
            "yr_value": n.yr_value,
            "quad_region": n.quad_region,
            "plot_xrv": n.plot_xrv,
            "plot_yrv": n.plot_yrv,
            "depending_gate_zid": n.depending_gate_zid,
            "depending_gate_name": n.depending_gate_name,
            "logical_items": list(n.logical_items),
            "params": [
                {
                    "data_index": p.data_index,
                    "fluorochrome": p.fluorochrome,
                    "label": p.label,
                    "is_scatter": p.is_scatter,
                    "signal_type": p.signal_type,
                    "data_min": p.data_min,
                    "data_max": p.data_max,
                    "raw": p.raw,
                }
                for p in n.params
            ],
            "geom": {
                "vertices": [list(v) for v in n.geom.vertices],
                "interval": list(n.geom.interval) if n.geom.interval else None,
                "bound": n.geom.bound,
            },
            "raw_fields": n.raw_fields,
        }
    payload = {
        "wtml_path": str(Path(wtml_path).resolve()),
        "root_zid": root_zid,
        "n_nodes": len(nodes),
        "nodes": nodes_json,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {"root_zid": root_zid, "n_nodes": len(nodes), "out_csv": str(out_p), "out_json": str(out_json)}


# -----------------------------
# Samples scanning
# -----------------------------

def _parse_marker_clone(stem: str) -> Tuple[str, str]:
    s = (stem or "").strip()
    if not s:
        return "", ""
    # Strip well-position prefixes often present in raw Infinity files (e.g., "A3 ").
    s = re.sub(r"^[A-Za-z]\d+\s+", "", s)
    if "_" not in s:
        return s, ""
    parts = s.split("_")
    marker = (parts[0] or "").strip()
    clone = "_".join(parts[1:]).strip()
    return marker, clone


def _discover_batch_key_path(samples_root: Path) -> Optional[Path]:
    candidates = [
        samples_root / "batchCorrectionKey.xlsx",
        samples_root / "batchCorrectionKey.csv",
        samples_root.parent / "batchCorrectionKey.xlsx",
        samples_root.parent / "batchCorrectionKey.csv",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _load_batch_key_mapping(path: Path) -> Dict[str, str]:
    """
    Read filename->batch mapping from batchCorrectionKey (xlsx or csv).
    Expected columns are like:
      - fcs file name
      - batch
    Falls back to first/second columns when headers differ.
    """
    mapping: Dict[str, str] = {}

    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        try:
            from openpyxl import load_workbook
        except Exception as e:
            raise RuntimeError(
                f"Batch key is Excel ({path.name}) but openpyxl is unavailable: {e}"
            )
        wb = load_workbook(filename=str(path), read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            return mapping

        header = [str(x).strip() if x is not None else "" for x in rows[0]]
        norm_header = [_norm(h) for h in header]
        file_col = None
        batch_col = None
        for i, h in enumerate(norm_header):
            if h in ("fcsfilename", "fcsfile", "filename", "fcsfilename"):
                file_col = i
            elif h == "batch":
                batch_col = i
        if file_col is None:
            file_col = 0
        if batch_col is None:
            batch_col = 1 if len(header) > 1 else 0

        for r in rows[1:]:
            if r is None:
                continue
            vals = list(r)
            if file_col >= len(vals) or batch_col >= len(vals):
                continue
            fn = str(vals[file_col]).strip() if vals[file_col] is not None else ""
            bt = str(vals[batch_col]).strip() if vals[batch_col] is not None else ""
            if fn and bt:
                mapping[fn] = bt
        return mapping

    # CSV fallback
    raw = path.read_text(encoding="utf-8", errors="replace")
    sample = raw[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample)
    except Exception:
        dialect = csv.excel
    reader = csv.DictReader(raw.splitlines(), dialect=dialect)
    if not reader.fieldnames:
        return mapping

    field_map = {_norm(f): f for f in reader.fieldnames}
    file_col = (
        field_map.get("fcsfilename")
        or field_map.get("fcsfile")
        or field_map.get("filename")
        or reader.fieldnames[0]
    )
    batch_col = field_map.get("batch") or (reader.fieldnames[1] if len(reader.fieldnames) > 1 else reader.fieldnames[0])

    for r in reader:
        fn = str((r.get(file_col) or "")).strip()
        bt = str((r.get(batch_col) or "")).strip()
        if fn and bt:
            mapping[fn] = bt
    return mapping


def scan_samples_root(samples_root: str) -> Dict[str, List[SampleItem]]:
    """
    Supports two layouts:
    1) Batched folders (legacy):
         samples_root/BatchA/*.fcs
         samples_root/BatchB/**/*.fcs
    2) Flat folder (rawFCSFiles):
         samples_root/*.fcs
       with batch names read from batchCorrectionKey.xlsx/csv.

    Returns {batch_name: [SampleItem...]} with absolute paths.
    """
    root = Path(samples_root)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Samples root folder not found or not a folder: {samples_root}")

    # Legacy mode: subfolders are batch names.
    batches: Dict[str, List[SampleItem]] = {}
    for batch_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        batch = batch_dir.name
        items: List[SampleItem] = []
        # recursive scan
        for f in sorted(batch_dir.rglob("*.fcs"), key=lambda p: str(p).lower()):
            if not f.is_file():
                continue
            rel = str(f.relative_to(batch_dir))
            stem = f.stem
            marker, clone = _parse_marker_clone(stem)
            items.append(SampleItem(
                batch=batch,
                file_path=str(f.resolve()),
                rel_path_in_batch=rel,
                file_name=f.name,
                marker=marker,
                clone=clone,
            ))
        if items:
            batches[batch] = items

    if batches:
        return batches

    # Flat mode: files directly under root, with batch from correction key.
    flat_files = sorted([p for p in root.glob("*.fcs") if p.is_file()], key=lambda p: p.name.lower())
    if not flat_files:
        raise RuntimeError(
            f"No .fcs files found under '{samples_root}' (neither in subfolders nor directly in root)."
        )

    key_path = _discover_batch_key_path(root)
    if key_path is None:
        raise FileNotFoundError(
            "No batchCorrectionKey file found for flat sample folder. "
            "Expected one of: batchCorrectionKey.xlsx / batchCorrectionKey.csv "
            "in the selected samples root or its parent folder."
        )

    key_map = _load_batch_key_mapping(key_path)
    if not key_map:
        raise RuntimeError(f"Batch key is empty or unreadable: {key_path}")
    key_map_lc = {k.lower(): v for k, v in key_map.items()}

    unmapped: List[str] = []
    for f in flat_files:
        batch = key_map.get(f.name) or key_map_lc.get(f.name.lower()) or "(unmapped)"
        if batch == "(unmapped)":
            unmapped.append(f.name)
        stem = f.stem
        marker, clone = _parse_marker_clone(stem)
        batches.setdefault(batch, []).append(
            SampleItem(
                batch=batch,
                file_path=str(f.resolve()),
                rel_path_in_batch=f.name,
                file_name=f.name,
                marker=marker,
                clone=clone,
            )
        )

    # If nothing mapped at all, fail loudly to avoid silent wrong grouping.
    if len(unmapped) == len(flat_files):
        raise RuntimeError(
            f"Batch key '{key_path}' did not match any FCS filenames in '{samples_root}'. "
            "Check key filename column values."
        )

    return batches


# -----------------------------
# Checkbox Treeview (tri-state)
# -----------------------------

class CheckboxTree(ttk.Frame):
    STATE_UNCHECKED = 0
    STATE_CHECKED = 1
    STATE_MIXED = 2

    def __init__(self, master: tk.Misc, *, title: str = "", height: int = 18):
        super().__init__(master)

        self._title = title

        self._img_unchecked = self._make_checkbox_image("unchecked")
        self._img_checked = self._make_checkbox_image("checked")
        self._img_mixed = self._make_checkbox_image("mixed")

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", padx=6, pady=(6, 0))

        self._title_label = ttk.Label(toolbar, text=self._title)
        self._title_label.pack(side="left")

        ttk.Label(toolbar, text="Search:").pack(side="right", padx=(6, 0))
        self._search_var = tk.StringVar(value="")
        self._search_entry = ttk.Entry(toolbar, textvariable=self._search_var, width=22)
        self._search_entry.pack(side="right", padx=(6, 0))
        self._search_entry.bind("<KeyRelease>", self._on_search_key)

        self._btn_all = ttk.Button(toolbar, text="All", width=6, command=self.check_all)
        self._btn_all.pack(side="right", padx=(6, 0))
        self._btn_none = ttk.Button(toolbar, text="None", width=6, command=self.uncheck_all)
        self._btn_none.pack(side="right", padx=(6, 0))

        self._tree = ttk.Treeview(self, show="tree", height=height)
        self._tree.pack(fill="both", expand=True, padx=6, pady=6)

        vsb = ttk.Scrollbar(self, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)
        vsb.place(in_=self._tree, relx=1.0, rely=0, relheight=1.0, anchor="ne")

        self._tree.bind("<Button-1>", self._on_click, add=True)
        self._tree.bind("<space>", self._on_space, add=True)

        self._state: Dict[str, int] = {}
        self._text: Dict[str, str] = {}
        self._payload: Dict[str, Any] = {}
        self._explicit_checked: Set[str] = set()

        # for search behavior
        self._last_search_hits: List[str] = []

    def update_node_text(self, item: str, text: str) -> None:
        self._tree.item(item, text=text)
        self._text[item] = text

    def set_node_tags(self, item: str, tags: List[str]) -> None:
        self._tree.item(item, tags=tuple(tags))

    def tree(self) -> ttk.Treeview:
        return self._tree

    def clear(self) -> None:
        for item in self._tree.get_children(""):
            self._tree.delete(item)
        self._state.clear()
        self._text.clear()
        self._payload.clear()
        self._explicit_checked.clear()
        self._search_var.set("")
        self._last_search_hits.clear()

    def insert_node(self, parent: str, text: str, *, payload: Any = None, open_: bool = True) -> str:
        item = self._tree.insert(parent, "end", text=text, image=self._img_unchecked, open=open_)
        self._state[item] = self.STATE_UNCHECKED
        self._text[item] = text
        self._payload[item] = payload
        return item

    def payload_of(self, item: str) -> Any:
        return self._payload.get(item)

    def set_item_state(
        self,
        item: str,
        state: int,
        *,
        propagate_children: bool = True,
        update_parents: bool = True,
        mark_explicit: bool = True,
    ) -> None:
        if state not in (self.STATE_UNCHECKED, self.STATE_CHECKED, self.STATE_MIXED):
            return
        self._state[item] = state
        self._tree.item(item, image=self._img_for_state(state))
        if mark_explicit:
            if state == self.STATE_CHECKED:
                self._explicit_checked.add(item)
            else:
                self._explicit_checked.discard(item)

        if propagate_children and state in (self.STATE_UNCHECKED, self.STATE_CHECKED):
            for child in self._tree.get_children(item):
                self.set_item_state(
                    child,
                    state,
                    propagate_children=True,
                    update_parents=False,
                    mark_explicit=mark_explicit,
                )

        if update_parents:
            self._refresh_parent_states(item)

    def toggle_item(self, item: str) -> None:
        cur = self._state.get(item, self.STATE_UNCHECKED)
        new = self.STATE_CHECKED if cur != self.STATE_CHECKED else self.STATE_UNCHECKED
        # Toggle only the clicked node; do not auto-toggle descendants.
        self.set_item_state(item, new, propagate_children=False, update_parents=True)

    def get_checked_items(self) -> List[str]:
        return [i for i, st in self._state.items() if st == self.STATE_CHECKED]

    def get_checked_payloads(self) -> List[Any]:
        return [self._payload.get(i) for i, st in self._state.items() if st == self.STATE_CHECKED]

    def get_explicit_checked_payloads(self) -> List[Any]:
        return [self._payload.get(i) for i in self._explicit_checked if self._state.get(i) == self.STATE_CHECKED]

    def check_all(self) -> None:
        for top in self._tree.get_children(""):
            self.set_item_state(top, self.STATE_CHECKED, propagate_children=True, update_parents=False)
        for top in self._tree.get_children(""):
            self._refresh_parent_states(top)

    def uncheck_all(self) -> None:
        for top in self._tree.get_children(""):
            self.set_item_state(top, self.STATE_UNCHECKED, propagate_children=True, update_parents=False)
        for top in self._tree.get_children(""):
            self._refresh_parent_states(top)

    def expand_all(self) -> None:
        def rec(x: str) -> None:
            self._tree.item(x, open=True)
            for c in self._tree.get_children(x):
                rec(c)
        for top in self._tree.get_children(""):
            rec(top)

    def collapse_all(self) -> None:
        def rec(x: str) -> None:
            self._tree.item(x, open=False)
            for c in self._tree.get_children(x):
                rec(c)
        for top in self._tree.get_children(""):
            rec(top)

    # ---- internal helpers ----

    def _img_for_state(self, st: int) -> tk.PhotoImage:
        if st == self.STATE_CHECKED:
            return self._img_checked
        if st == self.STATE_MIXED:
            return self._img_mixed
        return self._img_unchecked

    def _make_checkbox_image(self, kind: str) -> tk.PhotoImage:
        img = tk.PhotoImage(width=16, height=16)

        # white background
        for y in range(16):
            for x in range(16):
                img.put("#ffffff", (x, y))

        # border box
        border = "#333333"
        for x in range(2, 14):
            img.put(border, (x, 2))
            img.put(border, (x, 13))
        for y in range(2, 14):
            img.put(border, (2, y))
            img.put(border, (13, y))

        # inner fill
        for y in range(3, 13):
            for x in range(3, 13):
                img.put("#ffffff", (x, y))

        if kind == "checked":
            chk = "#0a7a0a"
            pts = [(4, 9), (5, 10), (6, 11), (7, 10), (8, 9), (9, 8), (10, 7), (11, 6)]
            for x, y in pts:
                img.put(chk, (x, y))
                if x + 1 < 16:
                    img.put(chk, (x + 1, y))
        elif kind == "mixed":
            bar = "#0a4a9a"
            for y in range(7, 10):
                for x in range(4, 12):
                    img.put(bar, (x, y))

        return img

    def _on_click(self, event: tk.Event) -> None:
        item = self._tree.identify_row(event.y)
        if not item:
            return
        col = self._tree.identify_column(event.x)
        if col != "#0":
            return
        bbox = self._tree.bbox(item, "#0")
        if not bbox:
            return
        x0, y0, w, h = bbox
        # Keep the expand/collapse indicator clickable, but make the checkbox
        # click target wider and shifted right of the indicator.
        checkbox_left = x0 + 14
        checkbox_right = x0 + 44
        if checkbox_left <= event.x <= checkbox_right:
            self.toggle_item(item)
            return "break"

    def _on_space(self, _event: tk.Event) -> str:
        sel = self._tree.selection()
        if sel:
            self.toggle_item(sel[0])
        return "break"

    def _refresh_parent_states(self, item: str) -> None:
        parent = self._tree.parent(item)
        if not parent:
            return
        children = self._tree.get_children(parent)
        if not children:
            return
        states = [self._state.get(c, self.STATE_UNCHECKED) for c in children]
        if all(st == self.STATE_CHECKED for st in states):
            new = self.STATE_CHECKED
        elif all(st == self.STATE_UNCHECKED for st in states):
            new = self.STATE_UNCHECKED
        else:
            new = self.STATE_MIXED
        self._state[parent] = new
        self._tree.item(parent, image=self._img_for_state(new))
        if new != self.STATE_CHECKED:
            self._explicit_checked.discard(parent)
        self._refresh_parent_states(parent)

    def _on_search_key(self, _event: tk.Event) -> None:
        q = (self._search_var.get() or "").strip().lower()
        if not q:
            self._last_search_hits.clear()
            return

        # find hits
        hits: List[str] = []
        for item, text in self._text.items():
            if q in (text or "").lower():
                hits.append(item)

        self._last_search_hits = hits
        if not hits:
            return

        # open ancestors of first hit and focus it
        target = hits[0]
        self._open_ancestors(target)
        self._tree.selection_set(target)
        self._tree.focus(target)
        self._tree.see(target)

    def _open_ancestors(self, item: str) -> None:
        p = self._tree.parent(item)
        while p:
            self._tree.item(p, open=True)
            p = self._tree.parent(p)


# -----------------------------
# App
# -----------------------------

class GateSampleMapperApp(ttk.Frame):
    APP_VERSION = "1.1"

    def __init__(self, master: tk.Tk):
        super().__init__(master)
        self.master = master

        # state
        self.gates_csv_path: str = ""
        self.samples_root: str = ""
        self.wtml_path: str = ""

        self.gates_by_zid: Dict[str, GateRow] = {}
        self.gate_children: Dict[str, List[str]] = {}
        self.gate_item_by_zid: Dict[str, str] = {}
        self._gate_path_cache: Dict[str, str] = {}

        self.samples_by_batch: Dict[str, List[SampleItem]] = {}
        self.sample_item_by_path: Dict[str, str] = {}

        # assignments: sample_path -> set(gate_zid)
        self.assignments: Dict[str, Set[str]] = {}

        # exportable gate settings:
        # gate_zid -> {"exportable": bool, "export_name": str}
        self.gate_export: Dict[str, Dict[str, Any]] = {}
        # sample_path -> {"export_name": str}
        self.sample_export: Dict[str, Dict[str, Any]] = {}
        self._remove_clone_default: bool = False
        self.classification_settings: Dict[str, Any] = self._default_classification_settings()
        self.class_density_reference_path: str = ""
        self.pretrained_classifier_path: str = ""

        self._build_ui()
        self._set_status("Ready.")

    def _default_classification_settings(self) -> Dict[str, Any]:
        return {
            "k_folds": 5,
            "left_tail_ratio_2sd_threshold": 1.0,
            "q95_low_threshold": 0.52,
            "q95_int_threshold": 1.42,
            "logreg_max_iter": 1000,
            "logreg_solver": "lbfgs",
            "include_nonclassical_cd9": False,
        }

    def _classification_cli_args(self) -> List[str]:
        s = dict(self._default_classification_settings())
        s.update(self.classification_settings or {})
        args = [
            "--k-folds",
            str(int(s.get("k_folds", 5))),
            "--left-tail-ratio-2sd-threshold",
            str(float(s.get("left_tail_ratio_2sd_threshold", 1.0))),
            "--q95-low-threshold",
            str(float(s.get("q95_low_threshold", 0.52))),
            "--q95-int-threshold",
            str(float(s.get("q95_int_threshold", 1.42))),
            "--logreg-max-iter",
            str(int(s.get("logreg_max_iter", 1000))),
            "--logreg-solver",
            str(s.get("logreg_solver", "lbfgs")),
        ]
        if bool(s.get("include_nonclassical_cd9", False)):
            args.append("--include-nonclassical-cd9")
        return args

    def toggle_exportable_for_checked_gates(self) -> None:
        zids = self._selected_gate_zids()
        if not zids:
            messagebox.showinfo("No gates selected", "Check at least one gate (left) to toggle exportable.")
            return

        selected_all_exportable = all(self._is_gate_exportable(zid) for zid in zids)
        # Desired behavior:
        # - If any selected gate is currently non-exportable: mark all selected as exportable.
        # - Only when all selected are already exportable: mark all selected as non-exportable.
        new_exportable = not selected_all_exportable

        for zid in zids:
            meta = self.gate_export.get(zid) or {}
            meta["exportable"] = new_exportable
            if not str(meta.get("export_name", "")).strip():
                g = self.gates_by_zid.get(zid)
                meta["export_name"] = g.name if g else ""
            self.gate_export[zid] = meta

        self._refresh_gate_tree_texts()
        self.refresh_assignment_view()
        action = "Enabled" if new_exportable else "Disabled"
        self._set_status(f"{action} exportable on {len(zids)} gate(s). Exportable total: {self._count_exportable_gates()}")

    def _is_gate_exportable(self, zid: str) -> bool:
        return bool((self.gate_export.get(zid) or {}).get("exportable", False))

    def _gate_export_name(self, zid: str) -> str:
        meta = self.gate_export.get(zid) or {}
        name = str(meta.get("export_name", "")).strip()
        if name:
            return name
        g = self.gates_by_zid.get(zid)
        return g.name if g else ""

    def _gate_display_text(self, zid: str) -> str:
        g = self.gates_by_zid.get(zid)
        if not g:
            return str(zid)

        base = g.name if not g.kind else f"{g.name} [{g.kind}]"

        if self._is_gate_exportable(zid):
            export_name = self._gate_export_name(zid)
            if export_name and export_name != g.name:
                return f"[E] {base}  =>  {export_name}"
            return f"[E] {base}"

        return base

    def _refresh_gate_tree_texts(self) -> None:
        # Update all gate nodes to reflect current exportable flags / export names
        for zid, item in self.gate_item_by_zid.items():
            self.gate_tree.update_node_text(item, self._gate_display_text(zid))
            if self._is_gate_exportable(zid):
                self.gate_tree.set_node_tags(item, ["exportable"])
            else:
                self.gate_tree.set_node_tags(item, [])

    def _count_exportable_gates(self) -> int:
        return sum(1 for zid in self.gates_by_zid.keys() if self._is_gate_exportable(zid))

    def _assigned_gate_zids(self) -> List[str]:
        zset: Set[str] = set()
        for gset in self.assignments.values():
            for gz in gset:
                zset.add(str(gz))
        return sorted(zset, key=lambda z: compute_gate_path(z, self.gates_by_zid, self._gate_path_cache).lower())

    def _assigned_sample_paths(self) -> List[str]:
        return sorted(set(self.assignments.keys()), key=lambda p: p.lower())

    def _sample_default_export_name(self, sample_path: str, remove_clone: bool = False) -> str:
        sm = self._sample_by_path(sample_path)
        if sm:
            if remove_clone and sm.marker:
                return sm.marker
            if sm.marker and sm.clone:
                return f"{sm.marker}_{sm.clone}"
            if sm.marker:
                return sm.marker
        return Path(sample_path).stem

    def _sample_export_name(self, sample_path: str) -> str:
        meta = self.sample_export.get(sample_path) or {}
        name = str(meta.get("export_name", "")).strip()
        if name:
            return name
        return self._sample_default_export_name(sample_path, remove_clone=False)

    def _prompt_export_name_overrides(self, gate_zids: List[str], sample_paths: List[str]) -> bool:
        """
        Modal popup shown before gated FCS export.
        Allows editing export filenames for all assigned gates and sample names
        (used as filename prefix) in one place.
        Returns True if user confirmed, False if cancelled.
        """
        if not gate_zids and not sample_paths:
            return True

        top = tk.Toplevel(self.master)
        top.title("Edit Export Filenames")
        top.transient(self.master)
        top.grab_set()
        top.geometry("1080x720")

        frm = ttk.Frame(top)
        frm.pack(fill="both", expand=True, padx=8, pady=8)

        ttk.Label(
            frm,
            text="Adjust gate and sample export names below. Final files are named as <sample>_<gate>.fcs",
        ).pack(anchor="w", pady=(0, 8))

        nb = ttk.Notebook(frm)
        nb.pack(fill="both", expand=True)

        # ----- Gate names tab -----
        gate_tab = ttk.Frame(nb)
        nb.add(gate_tab, text=f"Gates ({len(gate_zids)})")

        gate_wrap = ttk.Frame(gate_tab)
        gate_wrap.pack(fill="both", expand=True, padx=4, pady=4)

        gate_canvas = tk.Canvas(gate_wrap, highlightthickness=0)
        gate_scroll = ttk.Scrollbar(gate_wrap, orient="vertical", command=gate_canvas.yview)
        gate_canvas.configure(yscrollcommand=gate_scroll.set)
        gate_scroll.pack(side="right", fill="y")
        gate_canvas.pack(side="left", fill="both", expand=True)

        gate_inner = ttk.Frame(gate_canvas)
        gate_window = gate_canvas.create_window((0, 0), window=gate_inner, anchor="nw")

        def _on_gate_config(_evt: tk.Event) -> None:
            gate_canvas.configure(scrollregion=gate_canvas.bbox("all"))
            gate_canvas.itemconfigure(gate_window, width=gate_canvas.winfo_width())

        gate_inner.bind("<Configure>", _on_gate_config)
        gate_canvas.bind("<Configure>", _on_gate_config)

        ttk.Label(gate_inner, text="Gate", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 4))
        ttk.Label(gate_inner, text="Export Filename", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=1, sticky="ew", pady=(0, 4))
        gate_inner.columnconfigure(1, weight=1)

        name_vars: Dict[str, tk.StringVar] = {}
        for r, zid in enumerate(gate_zids, start=1):
            g = self.gates_by_zid.get(zid)
            gate_path = compute_gate_path(zid, self.gates_by_zid, self._gate_path_cache)
            gate_label = f"{g.name if g else zid}  ({gate_path})"
            ttk.Label(gate_inner, text=gate_label).grid(row=r, column=0, sticky="w", padx=(0, 10), pady=2)
            sv = tk.StringVar(value=self._gate_export_name(zid))
            name_vars[zid] = sv
            ent = ttk.Entry(gate_inner, textvariable=sv)
            ent.grid(row=r, column=1, sticky="ew", pady=2)

        # ----- Sample names tab -----
        sample_tab = ttk.Frame(nb)
        nb.add(sample_tab, text=f"Samples ({len(sample_paths)})")

        sample_top = ttk.Frame(sample_tab)
        sample_top.pack(fill="x", padx=4, pady=(6, 4))
        remove_clone_var = tk.BooleanVar(value=bool(self._remove_clone_default))

        sample_wrap = ttk.Frame(sample_tab)
        sample_wrap.pack(fill="both", expand=True, padx=4, pady=4)

        sample_canvas = tk.Canvas(sample_wrap, highlightthickness=0)
        sample_scroll = ttk.Scrollbar(sample_wrap, orient="vertical", command=sample_canvas.yview)
        sample_canvas.configure(yscrollcommand=sample_scroll.set)
        sample_scroll.pack(side="right", fill="y")
        sample_canvas.pack(side="left", fill="both", expand=True)

        sample_inner = ttk.Frame(sample_canvas)
        sample_window = sample_canvas.create_window((0, 0), window=sample_inner, anchor="nw")

        def _on_sample_config(_evt: tk.Event) -> None:
            sample_canvas.configure(scrollregion=sample_canvas.bbox("all"))
            sample_canvas.itemconfigure(sample_window, width=sample_canvas.winfo_width())

        sample_inner.bind("<Configure>", _on_sample_config)
        sample_canvas.bind("<Configure>", _on_sample_config)

        ttk.Label(sample_inner, text="Sample", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 4))
        ttk.Label(sample_inner, text="Export Sample Name", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=1, sticky="ew", pady=(0, 4))
        sample_inner.columnconfigure(1, weight=1)

        sample_name_vars: Dict[str, tk.StringVar] = {}
        sample_meta: Dict[str, str] = {}
        for r, sp in enumerate(sample_paths, start=1):
            sm = self._sample_by_path(sp)
            label = sm.file_name if sm else Path(sp).name
            if sm:
                label = f"{label}  [{sm.batch}]"
            sample_meta[sp] = label
            ttk.Label(sample_inner, text=label).grid(row=r, column=0, sticky="w", padx=(0, 10), pady=2)
            sv = tk.StringVar(value=self._sample_export_name(sp))
            sample_name_vars[sp] = sv
            ent = ttk.Entry(sample_inner, textvariable=sv)
            ent.grid(row=r, column=1, sticky="ew", pady=2)

        def apply_sample_defaults() -> None:
            use_short = bool(remove_clone_var.get())
            for sp, sv in sample_name_vars.items():
                sv.set(self._sample_default_export_name(sp, remove_clone=use_short))

        ttk.Checkbutton(
            sample_top,
            text="Remove clone suffix from sample names (MARKER_CLONE -> MARKER)",
            variable=remove_clone_var,
            command=apply_sample_defaults,
        ).pack(side="left")
        ttk.Button(sample_top, text="Apply Defaults", command=apply_sample_defaults).pack(side="left", padx=(10, 0))

        buttons = ttk.Frame(frm)
        buttons.pack(fill="x", pady=(10, 0))

        accepted = {"ok": False}

        def on_cancel() -> None:
            top.destroy()

        def on_ok() -> None:
            for zid, sv in name_vars.items():
                new_name = sv.get().strip()
                if not new_name:
                    g = self.gates_by_zid.get(zid)
                    messagebox.showwarning(
                        "Invalid export name",
                        f"Export name cannot be empty.\n\nGate: {g.name if g else zid}",
                        parent=top,
                    )
                    return

            for sp, sv in sample_name_vars.items():
                new_name = sv.get().strip()
                if not new_name:
                    messagebox.showwarning(
                        "Invalid sample export name",
                        f"Sample export name cannot be empty.\n\nSample: {sample_meta.get(sp, Path(sp).name)}",
                        parent=top,
                    )
                    return

            for zid, sv in name_vars.items():
                meta = self.gate_export.get(zid) or {}
                meta["export_name"] = sv.get().strip()
                meta["exportable"] = True
                self.gate_export[zid] = meta

            for sp, sv in sample_name_vars.items():
                self.sample_export[sp] = {"export_name": sv.get().strip()}
            self._remove_clone_default = bool(remove_clone_var.get())

            self._refresh_gate_tree_texts()
            self.refresh_assignment_view()
            accepted["ok"] = True
            top.destroy()

        ttk.Button(buttons, text="Cancel", command=on_cancel).pack(side="right")
        ttk.Button(buttons, text="Apply and Export", command=on_ok).pack(side="right", padx=(0, 8))

        top.protocol("WM_DELETE_WINDOW", on_cancel)
        self.master.wait_window(top)
        return bool(accepted["ok"])

    # ---------- UI ----------

    def _build_ui(self) -> None:
        self.master.title("Gate ↔ Sample Mapper")
        self.pack(fill="both", expand=True)

        # main vertical split
        vpaned = ttk.PanedWindow(self, orient="vertical")
        vpaned.pack(fill="both", expand=True)

        top = ttk.Frame(vpaned)
        bottom = ttk.Frame(vpaned)
        vpaned.add(top, weight=3)
        vpaned.add(bottom, weight=2)

        # top: horizontal split (gates | controls | samples)
        hpaned = ttk.PanedWindow(top, orient="horizontal")
        hpaned.pack(fill="both", expand=True)

        left = ttk.Frame(hpaned)
        mid = ttk.Frame(hpaned)
        right = ttk.Frame(hpaned)

        # Gate tree (left) is typically much wider than sample labels (right).
        hpaned.add(left, weight=5)
        hpaned.add(mid, weight=1)
        hpaned.add(right, weight=2)

        # left: gate tree
        self.gate_tree = CheckboxTree(left, title="Gates", height=20)
        self.gate_tree.pack(fill="both", expand=True)
        try:
            base_font = tkfont.nametofont("TkDefaultFont")
            bold_font = base_font.copy()
            bold_font.configure(weight="bold")
            self._gate_export_bold_font = bold_font
            self.gate_tree.tree().tag_configure("exportable", font=self._gate_export_bold_font)
        except Exception:
            self._gate_export_bold_font = None

        # right: sample tree
        self.sample_tree = CheckboxTree(right, title="Samples", height=20)
        self.sample_tree.pack(fill="both", expand=True)

        # menu
        self._build_menu()

        # mid: controls
        self._build_controls(mid)

        # bottom: assignment view
        self._build_assignment_view(bottom)

        # status bar
        self.status_var = tk.StringVar(value="")
        status = ttk.Label(self, textvariable=self.status_var, anchor="w")
        status.pack(fill="x", padx=6, pady=(0, 6))

    def _build_menu(self) -> None:
        menubar = tk.Menu(self.master)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Parse WTML -> Gates CSV...", command=self.parse_wtml_to_gates_csv_action)
        file_menu.add_separator()
        file_menu.add_command(label="Load Gates CSV...", command=self.load_gates_csv)
        file_menu.add_command(label="Load Samples Folder...", command=self.load_samples_folder)
        file_menu.add_separator()
        file_menu.add_command(label="Save Session...", command=self.save_session)
        file_menu.add_command(label="Load Session...", command=self.load_session)
        file_menu.add_separator()
        file_menu.add_command(label="Export Gated FCS...", command=self.export_gated_fcs)
        file_menu.add_command(label="Run KDE Extraction From Existing Gated FCS...", command=self.run_kde_from_existing_gated_fcs)
        file_menu.add_command(label="Classification Settings...", command=self.open_classification_settings)
        file_menu.add_command(label="Run Classification From Existing KDE...", command=self.run_classification_from_existing_kde)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.master.quit)

        edit_menu = tk.Menu(menubar, tearoff=0)
        edit_menu.add_command(label="Assign selected gates → selected samples", command=self.assign_selected)
        edit_menu.add_command(label="Unassign selected gates from selected samples", command=self.unassign_selected)
        edit_menu.add_separator()
        edit_menu.add_command(label="Clear ALL assignments", command=self.clear_assignments)

        edit_menu.add_separator()
        edit_menu.add_command(label="Toggle exportable for checked gates", command=self.toggle_exportable_for_checked_gates)
        edit_menu.add_separator()
        edit_menu.add_command(label="Classification Settings...", command=self.open_classification_settings)

        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="Expand all gates", command=self.gate_tree.expand_all)
        view_menu.add_command(label="Collapse all gates", command=self.gate_tree.collapse_all)
        view_menu.add_separator()
        view_menu.add_command(label="Expand all samples", command=self.sample_tree.expand_all)
        view_menu.add_command(label="Collapse all samples", command=self.sample_tree.collapse_all)
        view_menu.add_separator()
        view_menu.add_command(label="Refresh assignment view", command=self.refresh_assignment_view)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About", command=self.show_about)

        menubar.add_cascade(label="File", menu=file_menu)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        menubar.add_cascade(label="View", menu=view_menu)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.master.config(menu=menubar)

    def _build_controls(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)

        frm = ttk.Frame(parent)
        frm.pack(fill="both", expand=True, padx=10, pady=10)

        # Emphasize the primary step buttons.
        primary_btn_style: Optional[str] = None
        try:
            bold_font = tkfont.nametofont("TkDefaultFont").copy()
            bold_font.configure(weight="bold")
            self._primary_step_button_font = bold_font
            style = ttk.Style(frm)
            style.configure("PrimaryStep.TButton", font=self._primary_step_button_font, padding=(6, 5))
            primary_btn_style = "PrimaryStep.TButton"
        except Exception:
            primary_btn_style = None

        primary_btn_kwargs = {"style": primary_btn_style} if primary_btn_style else {}

        # load buttons
        btn_parse_wtml = ttk.Button(
            frm,
            text="Parse WTML -> Gates CSV...",
            command=self.parse_wtml_to_gates_csv_action,
            **primary_btn_kwargs,
        )
        btn_load_gates = ttk.Button(frm, text="Load Gates CSV...", command=self.load_gates_csv)
        btn_load_samples = ttk.Button(frm, text="Load Samples Folder...", command=self.load_samples_folder)
        btn_parse_wtml.pack(fill="x", pady=(0, 10))
        ttk.Separator(frm, orient="horizontal").pack(fill="x", pady=(8, 16))
        btn_load_gates.pack(fill="x", pady=(0, 10))
        btn_load_samples.pack(fill="x", pady=(0, 20))

        # mapping actions
        btn_toggle_exportable = ttk.Button(frm, text="Toggle exportable (checked gates)", command=self.toggle_exportable_for_checked_gates)
        btn_assign = ttk.Button(frm, text="Assign ▶", command=self.assign_selected)
        btn_unassign = ttk.Button(frm, text="Unassign ◀", command=self.unassign_selected)
        btn_clear = ttk.Button(frm, text="Clear assignments", command=self.clear_assignments)
        btn_toggle_exportable.pack(fill="x", pady=(0, 8))
        btn_assign.pack(fill="x", pady=(0, 6))
        btn_unassign.pack(fill="x", pady=(0, 6))
        btn_clear.pack(fill="x", pady=(0, 6))

        # export actions
        btn_export_fcs = ttk.Button(
            frm,
            text="Export Gated FCS...",
            command=self.export_gated_fcs,
            **primary_btn_kwargs,
        )
        btn_export_fcs.pack(fill="x", pady=(0, 12))
        ttk.Separator(frm, orient="horizontal").pack(fill="x", pady=(8, 20))
        btn_run_kde_only = ttk.Button(
            frm,
            text="Run KDE Extraction From Existing Gated FCS...",
            command=self.run_kde_from_existing_gated_fcs,
            **primary_btn_kwargs,
        )
        btn_run_kde_only.pack(fill="x", pady=(0, 12))
        ttk.Separator(frm, orient="horizontal").pack(fill="x", pady=(8, 20))
        btn_cls_settings = ttk.Button(frm, text="Classification Settings...", command=self.open_classification_settings)
        btn_cls_settings.pack(fill="x", pady=(0, 8))
        btn_run_cls_only = ttk.Button(
            frm,
            text="Run Classification From Existing KDE...",
            command=self.run_classification_from_existing_kde,
            **primary_btn_kwargs,
        )
        btn_run_cls_only.pack(fill="x", pady=(0, 16))
        ttk.Label(frm, text="Export names are editable in the export popup.").pack(fill="x", pady=(0, 12))

        # session actions
        btn_save_sess = ttk.Button(frm, text="Save Session...", command=self.save_session)
        btn_load_sess = ttk.Button(frm, text="Load Session...", command=self.load_session)
        btn_save_sess.pack(fill="x", pady=(0, 6))
        btn_load_sess.pack(fill="x", pady=(0, 12))

        # stats
        ttk.Separator(frm, orient="horizontal").pack(fill="x", pady=6)
        self.stats_var = tk.StringVar(value="Selected gates: 0\nSelected samples: 0\nAssignments: 0")
        self.stats_lbl = ttk.Label(frm, textvariable=self.stats_var, justify="left")
        self.stats_lbl.pack(fill="x", pady=(6, 0))

        # poll selection changes (simple)
        self._last_stats_tick = 0.0
        self.after(250, self._stats_tick)

    def _build_assignment_view(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(parent)
        toolbar.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 0))
        ttk.Button(toolbar, text="Refresh", command=self.refresh_assignment_view).pack(side="left")
        ttk.Button(toolbar, text="Expand all", command=self._assign_expand_all).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="Collapse all", command=self._assign_collapse_all).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="Remove selected node(s)", command=self.remove_selected_assign_nodes).pack(side="right")

        self.assign_tree = ttk.Treeview(parent, show="tree", height=12)
        self.assign_tree.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)

        vsb = ttk.Scrollbar(parent, orient="vertical", command=self.assign_tree.yview)
        self.assign_tree.configure(yscrollcommand=vsb.set)
        vsb.place(in_=self.assign_tree, relx=1.0, rely=0, relheight=1.0, anchor="ne")

        self._assign_payload: Dict[str, Any] = {}

    # ---------- Status / stats ----------

    def _set_status(self, msg: str) -> None:
        self.status_var.set(msg)

    def _stats_tick(self) -> None:
        # basic periodic refresh
        try:
            g_selected = self._selected_gate_zids()
            s_selected = self._selected_sample_paths()
            n_assign = sum(len(v) for v in self.assignments.values())
            self.stats_var.set(
                f"Selected gates: {len(g_selected)}\n"
                f"Selected samples: {len(s_selected)}\n"
                f"Assignments: {n_assign}"
            )
        except Exception:
            pass
        self.after(250, self._stats_tick)

    # ---------- Load gates ----------

    def load_gates_csv(self) -> None:
        initial = None
        # Prefer a nearby example gates file when available.
        for cand in (
            Path(self.gates_csv_path) if self.gates_csv_path else None,
            Path.cwd() / "output" / "export_gates.csv",
            Path.cwd() / "export_gates.csv",
            Path.cwd() / "data" / "export_gates.csv",
        ):
            if cand and cand.exists():
                initial = str(cand.parent)
                break

        path = filedialog.askopenfilename(
            title="Select Gates CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=initial
        )
        if not path:
            return

        try:
            self._load_gates_from_path(path)
            self._set_status(f"Loaded gates CSV: {path}")
        except Exception as e:
            messagebox.showerror("Failed to load gates CSV", str(e))
            self._set_status("Failed to load gates CSV.")

    def parse_wtml_to_gates_csv_action(self) -> None:
        initial_wtml_dir = str(Path(self.wtml_path).parent) if self.wtml_path and Path(self.wtml_path).exists() else str(Path.cwd() / "data")
        wtml_path = filedialog.askopenfilename(
            title="Select WTML Template",
            filetypes=[("WTML files", "*.WTML"), ("All files", "*.*")],
            initialdir=initial_wtml_dir,
        )
        if not wtml_path:
            return

        self.wtml_path = wtml_path
        suggested = Path.cwd() / "output" / f"{Path(wtml_path).stem}_parsed_gates.csv"
        out_csv = filedialog.asksaveasfilename(
            title="Save Parsed Gates CSV",
            defaultextension=".csv",
            initialfile=suggested.name,
            initialdir=str(suggested.parent),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not out_csv:
            return

        try:
            summary = parse_wtml_to_gates_csv(wtml_path, out_csv)
            self._set_status(f"Parsed WTML to gates CSV: {out_csv} (not loaded)")
            messagebox.showinfo(
                "WTML Parsed",
                "Parsed WTML successfully.\n\n"
                f"Nodes: {summary['n_nodes']}\n"
                f"Root z:Id: {summary['root_zid']}\n"
                f"CSV: {summary['out_csv']}\n"
                f"JSON: {summary.get('out_json','')}\n\n"
                "Next step: click 'Load Gates CSV...' to load gates into the left panel.",
            )
        except Exception as e:
            messagebox.showerror("WTML parse failed", str(e))
            self._set_status("Failed to parse WTML.")

    def _load_gates_from_path(self, path: str) -> None:
        gates, root_zids = read_gates_csv_export(path)
        children = build_gate_children_map(gates)

        self.gates_csv_path = path
        self.gates_by_zid = gates
        self.gate_children = children
        self._gate_path_cache.clear()

        old_export = dict(self.gate_export) if isinstance(getattr(self, "gate_export", None), dict) else {}
        self.gate_export = {}

        for zid, g in self.gates_by_zid.items():
            prev = old_export.get(zid, {})
            prev_exportable = bool(prev.get("exportable", False))
            prev_name = str(prev.get("export_name", "")).strip()

            self.gate_export[zid] = {
                "exportable": prev_exportable,
                "export_name": prev_name if prev_name else g.name,
            }

        # Drop stale gate assignments when a new gates file is loaded.
        valid_zids = set(self.gates_by_zid.keys())
        if self.assignments:
            cleaned: Dict[str, Set[str]] = {}
            for sp, zset in self.assignments.items():
                keep = set(z for z in zset if z in valid_zids)
                if keep:
                    cleaned[sp] = keep
            self.assignments = cleaned

        self._populate_gate_tree(root_zids)
        self._set_status(f"Loaded gates: {len(gates)} (roots: {len(root_zids)})")

        # refresh assignment view (gate display uses gate metadata)
        self.refresh_assignment_view()

    def _populate_gate_tree(self, root_zids: List[str]) -> None:
        self.gate_tree.clear()
        self.gate_item_by_zid.clear()

        # helper recursion
        def add_gate(zid: str, parent_item: str) -> None:
            g = self.gates_by_zid.get(zid)
            if not g:
                return
            text = self._gate_display_text(zid)
            item = self.gate_tree.insert_node(parent_item, text, payload={"type": "gate", "zid": zid}, open_=True)
            self.gate_item_by_zid[zid] = item

            for child_zid in self.gate_children.get(zid, []):
                add_gate(child_zid, item)

        # synthetic root nodes if multiple roots
        if len(root_zids) == 1:
            add_gate(root_zids[0], "")
        else:
            root_item = self.gate_tree.insert_node("", "All Gates", payload={"type": "group", "kind": "gates"}, open_=True)
            for rz in root_zids:
                add_gate(rz, root_item)

        self.gate_tree.expand_all()
        self._refresh_gate_tree_texts()

    # ---------- Load samples ----------

    def load_samples_folder(self) -> None:
        initial = None
        if self.samples_root and Path(self.samples_root).exists():
            initial = self.samples_root

        path = filedialog.askdirectory(title="Select Samples Root Folder", initialdir=initial)
        if not path:
            return

        try:
            self._load_samples_from_root(path)
            self._set_status(f"Loaded samples folder: {path}")
        except Exception as e:
            messagebox.showerror("Failed to load samples folder", str(e))
            self._set_status("Failed to load samples folder.")

    def _load_samples_from_root(self, root: str) -> None:
        batches = scan_samples_root(root)
        total = sum(len(v) for v in batches.values())

        self.samples_root = root
        self.samples_by_batch = batches

        # Drop stale sample assignments when samples root changes.
        valid_sample_paths: Set[str] = set()
        for items in batches.values():
            for s in items:
                valid_sample_paths.add(s.file_path)
        if self.assignments:
            self.assignments = {sp: zset for sp, zset in self.assignments.items() if sp in valid_sample_paths}
        # Keep sample export names only for currently loaded samples, and seed defaults for new samples.
        if self.sample_export:
            self.sample_export = {
                sp: meta
                for sp, meta in self.sample_export.items()
                if sp in valid_sample_paths and isinstance(meta, dict)
            }
        for sp in sorted(valid_sample_paths, key=lambda p: p.lower()):
            meta = self.sample_export.get(sp) or {}
            name = str(meta.get("export_name", "")).strip()
            if not name:
                meta["export_name"] = self._sample_default_export_name(
                    sp,
                    remove_clone=bool(self._remove_clone_default),
                )
            self.sample_export[sp] = meta

        self._populate_sample_tree()
        self._set_status(f"Loaded samples: {total} (batches: {len(batches)})")

        if "(unmapped)" in batches:
            messagebox.showwarning(
                "Unmapped samples",
                f"{len(batches.get('(unmapped)', []))} sample(s) were not found in batchCorrectionKey "
                "and were placed under '(unmapped)'.",
            )

        # refresh assignment view (sample display uses sample metadata)
        self.refresh_assignment_view()

    def _populate_sample_tree(self) -> None:
        self.sample_tree.clear()
        self.sample_item_by_path.clear()

        for batch in sorted(self.samples_by_batch.keys(), key=lambda x: x.lower()):
            batch_item = self.sample_tree.insert_node("", batch, payload={"type": "batch", "batch": batch}, open_=True)

            # group by marker for convenience (optional)
            # We'll create an intermediate level: Marker -> files
            marker_map: Dict[str, List[SampleItem]] = {}
            for s in self.samples_by_batch[batch]:
                marker_map.setdefault(s.marker or "(no marker)", []).append(s)

            for marker in sorted(marker_map.keys(), key=lambda x: x.lower()):
                marker_item = self.sample_tree.insert_node(batch_item, marker, payload={"type": "marker", "batch": batch, "marker": marker}, open_=False)

                # within marker: list samples
                for s in sorted(marker_map[marker], key=lambda x: (x.clone.lower(), x.rel_path_in_batch.lower(), x.file_name.lower())):
                    # display: clone + relative path if nested
                    base = s.file_name
                    if s.clone:
                        base = f"{s.marker}_{s.clone}.fcs"
                    text = base
                    if s.rel_path_in_batch != s.file_name:
                        text = f"{base}  ({s.rel_path_in_batch})"
                    item = self.sample_tree.insert_node(
                        marker_item,
                        text,
                        payload={"type": "sample", "sample": asdict(s)},
                        open_=False
                    )
                    self.sample_item_by_path[s.file_path] = item

        self.sample_tree.expand_all()

    # ---------- Selection helpers ----------

    def _selected_gate_zids(self) -> List[str]:
        out: List[str] = []
        for payload in self.gate_tree.get_explicit_checked_payloads():
            if isinstance(payload, dict) and payload.get("type") == "gate":
                out.append(str(payload.get("zid")))
        # stable order by gate path
        out = sorted(set(out), key=lambda z: compute_gate_path(z, self.gates_by_zid, self._gate_path_cache).lower())
        return out

    def _selected_sample_paths(self) -> List[str]:
        out: List[str] = []
        for payload in self.sample_tree.get_checked_payloads():
            if isinstance(payload, dict) and payload.get("type") == "sample":
                sdict = payload.get("sample") or {}
                p = str(sdict.get("file_path") or "")
                if p:
                    out.append(p)
        out = sorted(set(out), key=lambda p: p.lower())
        return out

    def _sample_by_path(self, sample_path: str) -> Optional[SampleItem]:
        # locate quickly by scanning batches
        for batch, items in self.samples_by_batch.items():
            for s in items:
                if s.file_path == sample_path:
                    return s
        return None

    # ---------- Assign / unassign ----------

    def assign_selected(self) -> None:
        if not self.gates_by_zid:
            messagebox.showwarning("No gates", "Load a gates CSV first.")
            return
        if not self.samples_by_batch:
            messagebox.showwarning("No samples", "Load a samples folder first.")
            return

        checked_gate_zids = self._selected_gate_zids()
        gate_zids = [gz for gz in checked_gate_zids if self._is_gate_exportable(gz)]
        sample_paths = self._selected_sample_paths()

        if not checked_gate_zids:
            messagebox.showinfo("Nothing to assign", "Check at least one gate.")
            return
        if not gate_zids:
            messagebox.showinfo(
                "No exportable gates selected",
                "None of the checked gates are marked exportable.\n\n"
                "Use: Edit -> Toggle exportable for checked gates\n"
                "or rename an export name (which marks it exportable)."
            )
            return
        if not sample_paths:
            messagebox.showinfo("Nothing to assign", "Select at least one sample.")
            return

        n_added = 0
        for sp in sample_paths:
            sset = self.assignments.setdefault(sp, set())
            before = len(sset)
            for gz in gate_zids:
                sset.add(gz)
            n_added += max(0, len(sset) - before)

        self.refresh_assignment_view()
        self._set_status(f"Assigned {len(gate_zids)} gate(s) to {len(sample_paths)} sample(s). (+{n_added} new pairs)")

    def unassign_selected(self) -> None:
        if not self.assignments:
            messagebox.showinfo("No assignments", "There are no assignments to remove.")
            return

        checked_gate_zids = self._selected_gate_zids()
        gate_zids = list(checked_gate_zids)
        sample_paths = self._selected_sample_paths()

        if not checked_gate_zids:
            messagebox.showinfo("Nothing to unassign", "Check at least one gate (left) to remove.")
            return
        if not sample_paths:
            messagebox.showinfo("Nothing to unassign", "Select at least one sample (right) to remove from.")
            return

        removed = 0
        for sp in sample_paths:
            if sp not in self.assignments:
                continue
            before = len(self.assignments[sp])
            self.assignments[sp].difference_update(set(gate_zids))
            after = len(self.assignments[sp])
            removed += max(0, before - after)
            if after == 0:
                del self.assignments[sp]

        self.refresh_assignment_view()
        self._set_status(f"Unassigned {len(gate_zids)} gate(s) from {len(sample_paths)} sample(s). (-{removed} pairs)")

    def clear_assignments(self) -> None:
        if not self.assignments:
            return
        if not messagebox.askyesno("Clear assignments", "Clear ALL assignments?"):
            return
        self.assignments.clear()
        self.refresh_assignment_view()
        self._set_status("Cleared all assignments.")

    # ---------- Assignment view tree ----------

    def refresh_assignment_view(self) -> None:
        # rebuild from scratch
        for item in self.assign_tree.get_children(""):
            self.assign_tree.delete(item)
        self._assign_payload.clear()

        if not self.assignments:
            root = self.assign_tree.insert("", "end", text="(No assignments yet)")
            self._assign_payload[root] = {"type": "info"}
            return

        # group by batch -> sample
        # build helper map sample_path -> SampleItem (best effort)
        sample_meta: Dict[str, SampleItem] = {}
        for batch, items in self.samples_by_batch.items():
            for s in items:
                sample_meta[s.file_path] = s

        # group assignments by batch
        batch_map: Dict[str, List[str]] = {}
        for sp in self.assignments.keys():
            sm = sample_meta.get(sp)
            batch = sm.batch if sm else "(unknown batch)"
            batch_map.setdefault(batch, []).append(sp)

        for batch in sorted(batch_map.keys(), key=lambda x: x.lower()):
            b_item = self.assign_tree.insert("", "end", text=batch, open=True)
            self._assign_payload[b_item] = {"type": "batch", "batch": batch}

            for sp in sorted(batch_map[batch], key=lambda p: p.lower()):
                sm = sample_meta.get(sp)
                if sm:
                    sample_text = sm.file_name
                    if sm.clone:
                        sample_text = f"{sm.marker}_{sm.clone}.fcs"
                    if sm.rel_path_in_batch != sm.file_name:
                        sample_text = f"{sample_text}  ({sm.rel_path_in_batch})"
                else:
                    sample_text = os.path.basename(sp)

                s_item = self.assign_tree.insert(b_item, "end", text=sample_text, open=False)
                self._assign_payload[s_item] = {"type": "sample", "sample_path": sp}

                gate_zids = sorted(self.assignments.get(sp, set()), key=lambda z: compute_gate_path(z, self.gates_by_zid, self._gate_path_cache).lower())
                for gz in gate_zids:
                    g = self.gates_by_zid.get(gz)
                    gate_path = compute_gate_path(gz, self.gates_by_zid, self._gate_path_cache)

                    export_name = self._gate_export_name(gz)  # falls back safely even if g is missing

                    if g and g.kind:
                        gtext = f"{export_name}  ({gate_path}) [{g.kind}]"
                    else:
                        gtext = f"{export_name}  ({gate_path})"
                    g_item = self.assign_tree.insert(s_item, "end", text=gtext, open=False)
                    self._assign_payload[g_item] = {"type": "gate", "sample_path": sp, "gate_zid": gz}

    def _assign_expand_all(self) -> None:
        def rec(item: str) -> None:
            self.assign_tree.item(item, open=True)
            for c in self.assign_tree.get_children(item):
                rec(c)
        for top in self.assign_tree.get_children(""):
            rec(top)

    def _assign_collapse_all(self) -> None:
        def rec(item: str) -> None:
            self.assign_tree.item(item, open=False)
            for c in self.assign_tree.get_children(item):
                rec(c)
        for top in self.assign_tree.get_children(""):
            rec(top)

    def remove_selected_assign_nodes(self) -> None:
        """
        Removes assignments based on selection in the assignment tree:
        - If selecting a gate node: removes that gate from that sample
        - If selecting a sample node: removes all gates from that sample
        - If selecting a batch node: removes all assignments in that batch
        """
        sel = list(self.assign_tree.selection())
        if not sel:
            return

        removed_pairs = 0
        removed_samples = 0

        # build sample_meta for batch membership
        sample_meta: Dict[str, SampleItem] = {}
        for batch, items in self.samples_by_batch.items():
            for s in items:
                sample_meta[s.file_path] = s

        # gather removals
        to_remove_gate_pairs: List[Tuple[str, str]] = []
        to_remove_samples: Set[str] = set()
        to_remove_batches: Set[str] = set()

        for item in sel:
            payload = self._assign_payload.get(item, {})
            t = payload.get("type")
            if t == "gate":
                sp = payload.get("sample_path")
                gz = payload.get("gate_zid")
                if sp and gz:
                    to_remove_gate_pairs.append((sp, gz))
            elif t == "sample":
                sp = payload.get("sample_path")
                if sp:
                    to_remove_samples.add(sp)
            elif t == "batch":
                b = payload.get("batch")
                if b:
                    to_remove_batches.add(b)

        # apply batch removals
        if to_remove_batches:
            for sp in list(self.assignments.keys()):
                sm = sample_meta.get(sp)
                b = sm.batch if sm else "(unknown batch)"
                if b in to_remove_batches:
                    removed_pairs += len(self.assignments.get(sp, set()))
                    removed_samples += 1
                    self.assignments.pop(sp, None)

        # apply sample removals
        for sp in to_remove_samples:
            if sp in self.assignments:
                removed_pairs += len(self.assignments[sp])
                removed_samples += 1
                del self.assignments[sp]

        # apply gate-pair removals
        for sp, gz in to_remove_gate_pairs:
            if sp in self.assignments and gz in self.assignments[sp]:
                self.assignments[sp].remove(gz)
                removed_pairs += 1
                if not self.assignments[sp]:
                    del self.assignments[sp]
                    removed_samples += 1

        self.refresh_assignment_view()
        self._set_status(f"Removed {removed_pairs} assignment pair(s) across {removed_samples} sample(s).")

    # ---------- Export ----------

    def export_mapping_csv(self) -> None:
        if not self.assignments:
            messagebox.showinfo("No assignments", "Nothing to export yet.")
            return

        initialfile = "gate_sample_mapping.csv"
        path = filedialog.asksaveasfilename(
            title="Export mapping to CSV",
            defaultextension=".csv",
            initialfile=initialfile,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not path:
            return

        try:
            self._write_mapping_csv(path)
            self._set_status(f"Exported mapping CSV: {path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            self._set_status("Failed to export mapping CSV.")

    def _write_mapping_csv(self, out_path: str) -> None:
        # sample meta quick map
        sample_meta: Dict[str, SampleItem] = {}
        for batch, items in self.samples_by_batch.items():
            for s in items:
                sample_meta[s.file_path] = s

        out_cols = [
            "batch",
            "sample_file",
            "sample_rel_path_in_batch",
            "sample_abs_path",
            "marker",
            "clone",
            "sample_export_name",
            "gate_zid",
            "gate_name",
            "gate_kind",
            "gate_path",
            "export_gate_name",
        ]

        gate_path_cache: Dict[str, str] = dict(self._gate_path_cache)

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=out_cols)
            w.writeheader()

            for sp in sorted(self.assignments.keys(), key=lambda p: p.lower()):
                sm = sample_meta.get(sp)
                if sm:
                    batch = sm.batch
                    sample_file = sm.file_name
                    rel = sm.rel_path_in_batch
                    marker = sm.marker
                    clone = sm.clone
                else:
                    batch = "(unknown)"
                    sample_file = os.path.basename(sp)
                    rel = sample_file
                    marker = ""
                    clone = ""

                for gz in sorted(self.assignments[sp], key=lambda z: compute_gate_path(z, self.gates_by_zid, gate_path_cache).lower()):
                    g = self.gates_by_zid.get(gz)
                    gate_name = g.name if g else ""
                    gate_kind = g.kind if g else ""
                    gate_path = compute_gate_path(gz, self.gates_by_zid, gate_path_cache)
                    export_gate_name = self._gate_export_name(gz)

                    w.writerow({
                        "batch": batch,
                        "sample_file": sample_file,
                        "sample_rel_path_in_batch": rel,
                        "sample_abs_path": sp,
                        "marker": marker,
                        "clone": clone,
                        "sample_export_name": self._sample_export_name(sp),
                        "gate_zid": gz,
                        "gate_name": gate_name,
                        "gate_kind": gate_kind,
                        "gate_path": gate_path,
                        "export_gate_name": export_gate_name,
                    })

        # keep cache updated
        self._gate_path_cache.update(gate_path_cache)

    def export_mapping_json(self) -> None:
        if not self.assignments:
            messagebox.showinfo("No assignments", "Nothing to export yet.")
            return

        initialfile = "gate_sample_mapping.json"
        path = filedialog.asksaveasfilename(
            title="Export mapping to JSON",
            defaultextension=".json",
            initialfile=initialfile,
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not path:
            return

        try:
            self._write_mapping_json(path)
            self._set_status(f"Exported mapping JSON: {path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            self._set_status("Failed to export mapping JSON.")

    def _write_mapping_json(self, out_path: str) -> None:
        # sample meta quick map
        sample_meta: Dict[str, Dict[str, Any]] = {}
        for batch, items in self.samples_by_batch.items():
            for s in items:
                sample_meta[s.file_path] = asdict(s)

        gate_path_cache: Dict[str, str] = dict(self._gate_path_cache)
        gates_min: Dict[str, Dict[str, Any]] = {}
        for gz, g in self.gates_by_zid.items():
            gates_min[gz] = {
                "zid": g.zid,
                "name": g.name,
                "kind": g.kind,
                "parent_zid": g.parent_zid,
                "is_root": g.is_root,
                "path": compute_gate_path(gz, self.gates_by_zid, gate_path_cache),
                "exportable": self._is_gate_exportable(gz),
                "export_name": self._gate_export_name(gz),
            }

        payload = {
            "version": self.APP_VERSION,
            "exported_at_unix": int(time.time()),
            "gates_csv_path": self.gates_csv_path,
            "samples_root": self.samples_root,
            "gates": gates_min,
            "gate_export": self.gate_export,
            "sample_export": self.sample_export,
            "remove_clone_default": bool(self._remove_clone_default),
            "classification_settings": self.classification_settings,
            "class_density_reference_path": self.class_density_reference_path,
            "samples": sample_meta,
            "assignments": { sp: sorted(list(gset)) for sp, gset in self.assignments.items() },
        }

        Path(out_path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        self._gate_path_cache.update(gate_path_cache)

    def open_classification_settings(self) -> None:
        defaults = self._default_classification_settings()
        current = dict(defaults)
        current.update(self.classification_settings or {})

        top = tk.Toplevel(self.master)
        top.title("Classification Settings")
        top.transient(self.master)
        top.grab_set()
        top.geometry("560x420")

        frm = ttk.Frame(top)
        frm.pack(fill="both", expand=True, padx=10, pady=10)
        frm.columnconfigure(1, weight=1)

        ttk.Label(
            frm,
            text=(
                "Tune classifier/post-rule parameters used by HDFtoClassification.\n"
                "These settings affect both End-to-End and Classification-only runs."
            ),
            justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        k_folds_var = tk.StringVar(value=str(current.get("k_folds", defaults["k_folds"])))
        left_tail_var = tk.StringVar(value=str(current.get("left_tail_ratio_2sd_threshold", defaults["left_tail_ratio_2sd_threshold"])))
        q95_low_var = tk.StringVar(value=str(current.get("q95_low_threshold", defaults["q95_low_threshold"])))
        q95_int_var = tk.StringVar(value=str(current.get("q95_int_threshold", defaults["q95_int_threshold"])))
        max_iter_var = tk.StringVar(value=str(current.get("logreg_max_iter", defaults["logreg_max_iter"])))
        solver_var = tk.StringVar(value=str(current.get("logreg_solver", defaults["logreg_solver"])))
        include_nc_cd9_var = tk.BooleanVar(value=bool(current.get("include_nonclassical_cd9", defaults["include_nonclassical_cd9"])))

        row = 1
        ttk.Label(frm, text="Cross-validation folds (k)").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=k_folds_var).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Label(frm, text="Class-2 override threshold (left_tail_ratio_2sd)").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=left_tail_var).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Label(frm, text="Density threshold: q95 Low").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=q95_low_var).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Label(frm, text="Density threshold: q95 Int").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=q95_int_var).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Label(frm, text="LogisticRegression max_iter").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=max_iter_var).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Label(frm, text="LogisticRegression solver").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frm, textvariable=solver_var).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Checkbutton(
            frm,
            text="Include NonClassical_CD9 in training (default method excludes it)",
            variable=include_nc_cd9_var,
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 4))
        row += 1

        ttk.Label(
            frm,
            text=(
                "Density rule uses: q95 < Low => Low; Low <= q95 < Int => Int; q95 >= Int => High.\n"
                "Class-2 override applies before density assignment."
            ),
            justify="left",
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 8))

        btns = ttk.Frame(frm)
        btns.grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        def on_reset() -> None:
            k_folds_var.set(str(defaults["k_folds"]))
            left_tail_var.set(str(defaults["left_tail_ratio_2sd_threshold"]))
            q95_low_var.set(str(defaults["q95_low_threshold"]))
            q95_int_var.set(str(defaults["q95_int_threshold"]))
            max_iter_var.set(str(defaults["logreg_max_iter"]))
            solver_var.set(str(defaults["logreg_solver"]))
            include_nc_cd9_var.set(bool(defaults["include_nonclassical_cd9"]))

        def on_save() -> None:
            try:
                k_folds = int(k_folds_var.get().strip())
                left_tail = float(left_tail_var.get().strip())
                q95_low = float(q95_low_var.get().strip())
                q95_int = float(q95_int_var.get().strip())
                max_iter = int(max_iter_var.get().strip())
                solver = solver_var.get().strip()
            except Exception:
                messagebox.showwarning("Invalid settings", "Please enter valid numeric values.", parent=top)
                return

            if k_folds < 2:
                messagebox.showwarning("Invalid settings", "k-folds must be at least 2.", parent=top)
                return
            if max_iter < 1:
                messagebox.showwarning("Invalid settings", "max_iter must be at least 1.", parent=top)
                return
            if not solver:
                messagebox.showwarning("Invalid settings", "Solver cannot be empty.", parent=top)
                return
            if q95_int < q95_low:
                messagebox.showwarning(
                    "Invalid settings",
                    "q95 Int threshold must be greater than or equal to q95 Low threshold.",
                    parent=top,
                )
                return

            self.classification_settings = {
                "k_folds": k_folds,
                "left_tail_ratio_2sd_threshold": left_tail,
                "q95_low_threshold": q95_low,
                "q95_int_threshold": q95_int,
                "logreg_max_iter": max_iter,
                "logreg_solver": solver,
                "include_nonclassical_cd9": bool(include_nc_cd9_var.get()),
            }
            self._set_status("Updated classification settings.")
            top.destroy()

        ttk.Button(btns, text="Reset Defaults", command=on_reset).pack(side="left")
        ttk.Button(btns, text="Cancel", command=top.destroy).pack(side="right")
        ttk.Button(btns, text="Save", command=on_save).pack(side="right", padx=(0, 8))

        self.master.wait_window(top)

    def _ensure_wtml_for_export(self) -> str:
        wtml_path = self.wtml_path if self.wtml_path and Path(self.wtml_path).exists() else ""
        if wtml_path:
            return wtml_path

        initial_wtml_dir = str(Path.cwd() / "data")
        picked = filedialog.askopenfilename(
            title="Select WTML template",
            filetypes=[("WTML files", "*.WTML"), ("All files", "*.*")],
            initialdir=initial_wtml_dir,
        )
        if not picked:
            return ""
        self.wtml_path = picked
        return picked

    def _prompt_class_density_reference_file(self) -> str:
        """
        Always prompt for the class/density reference workbook used by
        HDFtoClassification (e.g., CD1-10.xlsx).
        Remembers the last successful selection for convenience.
        """
        preferred: Optional[Path] = None
        if self.class_density_reference_path:
            p = Path(self.class_density_reference_path)
            if p.exists():
                preferred = p

        if preferred is None:
            default_p = Path.cwd() / "data" / "CD1-10.xlsx"
            if default_p.exists():
                preferred = default_p

        initialdir = str((preferred.parent if preferred else (Path.cwd() / "data")).resolve())
        initialfile = preferred.name if preferred else "CD1-10.xlsx"

        picked = filedialog.askopenfilename(
            title="Select Class/Density Reference XLSX",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")],
            initialdir=initialdir,
            initialfile=initialfile,
        )
        if not picked:
            return ""

        picked_path = Path(picked)
        if not picked_path.exists():
            messagebox.showerror("Reference file not found", f"Selected file does not exist:\n{picked_path}")
            return ""

        self.class_density_reference_path = str(picked_path)
        return self.class_density_reference_path

    def _prompt_pretrained_classifier_file(self) -> str:
        """
        Prompt for an existing .joblib classifier artifact to run inference-only
        classification without retraining.
        """
        preferred: Optional[Path] = None
        if self.pretrained_classifier_path:
            p = Path(self.pretrained_classifier_path)
            if p.exists():
                preferred = p

        if preferred is None:
            default_p = Path.cwd() / "output" / "hdf_classifier.joblib"
            if default_p.exists():
                preferred = default_p

        initialdir = str((preferred.parent if preferred else (Path.cwd() / "output")).resolve())
        initialfile = preferred.name if preferred else "hdf_classifier.joblib"

        picked = filedialog.askopenfilename(
            title="Select Existing Classifier Artifact (.joblib)",
            filetypes=[("Joblib files", "*.joblib"), ("All files", "*.*")],
            initialdir=initialdir,
            initialfile=initialfile,
        )
        if not picked:
            return ""

        picked_path = Path(picked)
        if not picked_path.exists():
            messagebox.showerror("Classifier file not found", f"Selected file does not exist:\n{picked_path}")
            return ""

        self.pretrained_classifier_path = str(picked_path)
        return self.pretrained_classifier_path

    def _run_cli_step(self, cmd: List[str], step_name: str) -> str:
        self._set_status(step_name)
        self.master.update_idletasks()
        cp = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path(__file__).parent))
        stdout = (cp.stdout or "").strip()
        stderr = (cp.stderr or "").strip()
        if cp.returncode != 0:
            detail = stderr or stdout or f"Exited with code {cp.returncode}"
            raise RuntimeError(f"{step_name} failed.\n\n{detail}")
        return stdout

    def _write_split_batch_key_from_manifest(self, manifest_csv: str, out_csv: str) -> int:
        """
        Build filename->batch mapping for fcsToPDF from exporter manifest.
        Returns number of rows written.
        """
        keep_status = {"written", "exists_skip"}
        rows = list(csv.DictReader(Path(manifest_csv).read_text(encoding="utf-8", errors="replace").splitlines()))
        by_file: Dict[str, str] = {}
        for r in rows:
            status = str(r.get("status") or "").strip()
            if status not in keep_status:
                continue
            fn = str(r.get("output_file") or "").strip()
            bt = str(r.get("batch") or "").strip()
            if not fn or not bt:
                continue
            by_file[fn] = bt

        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["fcs file name", "batch"])
            for fn in sorted(by_file.keys(), key=lambda x: x.lower()):
                w.writerow([fn, by_file[fn]])
        return len(by_file)

    def _write_split_sample_meta_from_manifest(self, manifest_csv: str, out_csv: str) -> int:
        """
        Build explicit file metadata (marker/celltype/batch) for fcsToPDF.
        Returns number of rows written.
        """
        keep_status = {"written", "exists_skip"}
        rows = list(csv.DictReader(Path(manifest_csv).read_text(encoding="utf-8", errors="replace").splitlines()))
        by_file: Dict[str, Dict[str, str]] = {}
        for r in rows:
            status = str(r.get("status") or "").strip()
            if status not in keep_status:
                continue
            fn = str(r.get("output_file") or "").strip()
            if not fn:
                continue
            meta = by_file.setdefault(fn, {})
            marker = str(r.get("marker") or "").strip()
            celltype = str(r.get("export_gate_name") or "").strip() or str(r.get("gate_name") or "").strip()
            batch = str(r.get("batch") or "").strip()
            sample_export_name = str(r.get("sample_export_name") or "").strip()
            if marker:
                meta["marker"] = marker
            if celltype:
                meta["celltype"] = celltype
            if batch:
                meta["batch"] = batch
            if sample_export_name:
                meta["sample_export_name"] = sample_export_name

        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            cols = ["fcs file name", "batch", "marker", "celltype", "sample_export_name"]
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for fn in sorted(by_file.keys(), key=lambda x: x.lower()):
                m = by_file[fn]
                w.writerow(
                    {
                        "fcs file name": fn,
                        "batch": m.get("batch", ""),
                        "marker": m.get("marker", ""),
                        "celltype": m.get("celltype", ""),
                        "sample_export_name": m.get("sample_export_name", ""),
                    }
                )
        return len(by_file)

    def export_gated_fcs(self) -> None:
        if not self.assignments:
            messagebox.showinfo("No assignments", "Nothing to export yet.")
            return

        script_path = Path(__file__).with_name("wtml_batch_export_fcs.py")
        if not script_path.exists():
            messagebox.showerror("Missing script", f"Batch export script not found:\n{script_path}")
            return

        wtml_path = self._ensure_wtml_for_export()
        if not wtml_path:
            return

        initial_out = str(Path.cwd() / "output")
        outdir = filedialog.askdirectory(title="Select Output Folder For Gated FCS Files", initialdir=initial_out)
        if not outdir:
            return

        # Allow bulk edit of export filenames before writing mapping/exporting FCS.
        assigned_gate_zids = self._assigned_gate_zids()
        assigned_sample_paths = self._assigned_sample_paths()
        if not self._prompt_export_name_overrides(assigned_gate_zids, assigned_sample_paths):
            self._set_status("Export cancelled.")
            return

        overwrite = messagebox.askyesno(
            "Overwrite existing files?",
            "If output files already exist, do you want to overwrite them?",
        )

        tmp_mapping = None
        try:
            outdir_path = Path(outdir)
            manifest_path = outdir_path / "gated_export_manifest.csv"
            gated_batch_key_path = outdir_path / "batchCorrectionKey.csv"
            gated_meta_path = outdir_path / "splitFCS_sampleMeta.csv"

            with tempfile.NamedTemporaryFile(prefix="gate_map_", suffix=".csv", delete=False) as tf:
                tmp_mapping = tf.name
            self._write_mapping_csv(tmp_mapping)

            cmd = [
                sys.executable,
                str(script_path),
                "--wtml",
                str(wtml_path),
                "--mapping-csv",
                str(tmp_mapping),
                "--outdir",
                str(outdir),
                "--manifest-csv",
                str(manifest_path),
            ]
            if overwrite:
                cmd.append("--overwrite")

            out_msg = self._run_cli_step(cmd, "Exporting gated FCS files...")
            n_key = self._write_split_batch_key_from_manifest(str(manifest_path), str(gated_batch_key_path))
            n_meta = self._write_split_sample_meta_from_manifest(str(manifest_path), str(gated_meta_path))
            if n_key <= 0:
                raise RuntimeError(
                    "Export completed, but failed to generate batchCorrectionKey.csv from manifest. "
                    "Please check exporter manifest contents."
                )
            tail = "\n".join(out_msg.splitlines()[-12:]) if out_msg else ""
            messagebox.showinfo(
                "Export completed",
                "Gated FCS export completed.\n\n"
                f"Output folder:\n{outdir}\n\n"
                f"Manifest:\n{manifest_path}\n\n"
                f"Batch key (for KDE extraction):\n{gated_batch_key_path}  (rows: {n_key})\n\n"
                f"Sample metadata:\n{gated_meta_path}  (rows: {n_meta})\n\n"
                f"{tail}",
            )
            self._set_status(f"Exported gated FCS files to: {outdir}")
        except Exception as e:
            messagebox.showerror("Export gated FCS failed", str(e))
            self._set_status("Failed to export gated FCS files.")
        finally:
            if tmp_mapping:
                try:
                    Path(tmp_mapping).unlink(missing_ok=True)
                except Exception:
                    pass

    def run_kde_from_existing_gated_fcs(self) -> None:
        """
        KDE-only workflow for rapid iteration:
          - Reuse existing gated FCS files
          - Run fcsToPDF.py
          - Write pdfDf_fmo.pkl directly into the selected output folder
        """
        fcs_to_pdf = Path(__file__).with_name("fcsToPDF.py")
        if not fcs_to_pdf.exists():
            messagebox.showerror("Missing script", f"fcsToPDF script not found:\n{fcs_to_pdf}")
            return

        initial_fcs_root = str(Path.cwd() / "output")
        picked_fcs_root = filedialog.askdirectory(
            title="Select Existing Gated FCS Folder",
            initialdir=initial_fcs_root,
        )
        if not picked_fcs_root:
            return

        fcs_root = Path(picked_fcs_root)
        if not fcs_root.exists():
            messagebox.showerror("Invalid folder", f"Selected folder does not exist:\n{fcs_root}")
            return
        if not any(True for _ in fcs_root.rglob("*.fcs")):
            messagebox.showerror("No FCS files", f"No .fcs files were found under:\n{fcs_root}")
            return

        initial_out = str(Path.cwd() / "output")
        out_root = filedialog.askdirectory(
            title="Select Output Folder For KDE Extraction Run",
            initialdir=initial_out,
        )
        if not out_root:
            return

        out_root_path = Path(out_root)
        out_root_path.mkdir(parents=True, exist_ok=True)
        pdf_pkl = out_root_path / "pdfDf_fmo.pkl"
        if pdf_pkl.exists():
            overwrite_pdf = messagebox.askyesno(
                "Overwrite existing KDE file?",
                f"{pdf_pkl}\nalready exists.\n\nDo you want to overwrite it?",
            )
            if not overwrite_pdf:
                self._set_status("KDE extraction cancelled.")
                return

        manifest_path: Optional[Path] = None
        for cand in (
            fcs_root / "gated_export_manifest.csv",
            fcs_root.parent / "gated_export_manifest.csv",
        ):
            if cand.exists():
                manifest_path = cand
                break

        batch_key_path: Optional[Path] = None
        sample_meta_path: Optional[Path] = None
        temp_paths: List[Path] = []

        try:
            # Prefer keys generated directly into the gated-FCS folder at export time.
            if batch_key_path is None:
                for cand in (
                    fcs_root / "batchCorrectionKey.csv",
                    fcs_root / "batchCorrectionKey.xlsx",
                    fcs_root / "splitFCS_batchCorrectionKey.csv",
                    fcs_root.parent / "splitFCS_batchCorrectionKey.csv",
                    fcs_root.parent / "batchCorrectionKey.csv",
                    fcs_root.parent / "batchCorrectionKey.xlsx",
                ):
                    if cand.exists():
                        batch_key_path = cand
                        break

            if sample_meta_path is None:
                for cand in (
                    fcs_root / "splitFCS_sampleMeta.csv",
                    fcs_root.parent / "splitFCS_sampleMeta.csv",
                ):
                    if cand.exists():
                        sample_meta_path = cand
                        break

            # If no key found, derive one from manifest when available.
            if batch_key_path is None and manifest_path is not None:
                with tempfile.NamedTemporaryFile(prefix="splitFCS_batchCorrectionKey_", suffix=".csv", delete=False) as tf_key:
                    split_batch_key = Path(tf_key.name)
                with tempfile.NamedTemporaryFile(prefix="splitFCS_sampleMeta_", suffix=".csv", delete=False) as tf_meta:
                    split_meta_csv = Path(tf_meta.name)
                temp_paths.extend([split_batch_key, split_meta_csv])

                n_key = self._write_split_batch_key_from_manifest(str(manifest_path), str(split_batch_key))
                n_meta = self._write_split_sample_meta_from_manifest(str(manifest_path), str(split_meta_csv))
                if n_key > 0:
                    batch_key_path = split_batch_key
                if n_meta > 0 and sample_meta_path is None:
                    sample_meta_path = split_meta_csv

            if batch_key_path is None:
                picked_key = filedialog.askopenfilename(
                    title="Select Batch Key (batchCorrectionKey.csv/.xlsx)",
                    filetypes=[
                        ("CSV files", "*.csv"),
                        ("Excel files", "*.xlsx *.xls"),
                        ("All files", "*.*"),
                    ],
                    initialdir=str(fcs_root),
                )
                if not picked_key:
                    self._set_status("KDE extraction cancelled.")
                    return
                batch_key_path = Path(picked_key)

            cmd = [
                sys.executable,
                str(fcs_to_pdf),
                "--fcs-root",
                str(fcs_root),
                "--batch-key",
                str(batch_key_path),
                "--transform-mode",
                "flowkit_biex",
                "--out-pkl",
                str(pdf_pkl),
            ]
            if sample_meta_path is not None and sample_meta_path.exists():
                cmd.extend(["--sample-meta-csv", str(sample_meta_path)])

            out = self._run_cli_step(cmd, "Running KDE extraction from existing gated FCS...")
            tail = "\n".join(out.splitlines()[-12:]) if out else ""
            self._set_status(f"KDE extraction finished: {pdf_pkl}")
            messagebox.showinfo(
                "KDE extraction completed",
                "KDE extraction run completed successfully.\n\n"
                f"Gated FCS folder:\n{fcs_root}\n\n"
                f"Output folder:\n{out_root_path}\n\n"
                f"KDE pickle:\n{pdf_pkl}\n\n"
                f"Batch key used:\n{batch_key_path}\n\n"
                f"Sample metadata used:\n{sample_meta_path if sample_meta_path is not None else '(none)'}\n\n"
                + tail,
            )
        except Exception as e:
            msg = str(e)
            if "missing batch mapping" in msg:
                msg += (
                    "\n\nHint: provide a batchCorrectionKey file that includes all exported FCS filenames, "
                    "or place a gated_export_manifest.csv next to the selected gated FCS folder."
                )
            messagebox.showerror("KDE extraction failed", msg)
            self._set_status("KDE extraction failed.")
        finally:
            for p in temp_paths:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

    def run_end_to_end_pipeline(self) -> None:
        """
        End-to-end workflow:
          1) Export assigned gated populations as FCS
          2) Build split-file batch key + sample metadata from export manifest
          3) Run fcsToPDF.py on split files (FlowKit transform mode)
          4) Run HDFtoClassification.py on produced pickle
        """
        if not self.assignments:
            messagebox.showinfo("No assignments", "Nothing to run yet. Assign at least one exportable gate first.")
            return

        exporter = Path(__file__).with_name("wtml_batch_export_fcs.py")
        fcs_to_pdf = Path(__file__).with_name("fcsToPDF.py")
        hdf_cls = Path(__file__).with_name("HDFtoClassification.py")
        missing = [str(p) for p in (exporter, fcs_to_pdf, hdf_cls) if not p.exists()]
        if missing:
            messagebox.showerror("Missing scripts", "Required script(s) not found:\n\n" + "\n".join(missing))
            return

        wtml_path = self._ensure_wtml_for_export()
        if not wtml_path:
            return

        initial_out = str(Path.cwd() / "output")
        out_root = filedialog.askdirectory(
            title="Select Output Folder For End-to-End Pipeline Run",
            initialdir=initial_out,
        )
        if not out_root:
            return

        run_dir = Path(out_root) / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}"
        gated_dir = run_dir / "splitFCSfiles"
        mapping_csv = run_dir / "gate_sample_mapping.csv"
        manifest_csv = run_dir / "gated_export_manifest.csv"
        split_batch_key = run_dir / "splitFCS_batchCorrectionKey.csv"
        split_meta_csv = run_dir / "splitFCS_sampleMeta.csv"
        pdf_pkl = run_dir / "pdfDf_fmo.pkl"
        final_csv = run_dir / "cellTypeSpecificClassDensities_final.csv"
        training_csv = run_dir / "patrickTrainingData.csv"
        model_artifact = run_dir / "hdf_classifier.joblib"

        assigned_gate_zids = self._assigned_gate_zids()
        assigned_sample_paths = self._assigned_sample_paths()
        if not self._prompt_export_name_overrides(assigned_gate_zids, assigned_sample_paths):
            self._set_status("End-to-end pipeline cancelled.")
            return

        overwrite = messagebox.askyesno(
            "Overwrite existing files?",
            "If output files already exist, do you want to overwrite them?",
        )

        picked_benchmark = self._prompt_class_density_reference_file()
        if not picked_benchmark:
            self._set_status("End-to-end pipeline cancelled.")
            return
        benchmark_xlsx = Path(picked_benchmark)

        run_dir.mkdir(parents=True, exist_ok=True)
        step_outputs: List[str] = []

        try:
            # Step 1: write mapping + export gated FCS.
            self._write_mapping_csv(str(mapping_csv))
            cmd_export = [
                sys.executable,
                str(exporter),
                "--wtml",
                str(wtml_path),
                "--mapping-csv",
                str(mapping_csv),
                "--outdir",
                str(gated_dir),
                "--manifest-csv",
                str(manifest_csv),
            ]
            if overwrite:
                cmd_export.append("--overwrite")
            out_export = self._run_cli_step(cmd_export, "Step 1/3: Exporting gated FCS files...")
            step_outputs.append("Export:\n" + "\n".join(out_export.splitlines()[-8:]))

            # Step 2: build key/meta + run fcsToPDF on split files.
            n_key = self._write_split_batch_key_from_manifest(str(manifest_csv), str(split_batch_key))
            n_meta = self._write_split_sample_meta_from_manifest(str(manifest_csv), str(split_meta_csv))
            if n_key <= 0:
                raise RuntimeError("No split batch-key rows were generated from export manifest.")
            if n_meta <= 0:
                raise RuntimeError("No split sample-metadata rows were generated from export manifest.")
            cmd_pdf = [
                sys.executable,
                str(fcs_to_pdf),
                "--fcs-root",
                str(gated_dir),
                "--batch-key",
                str(split_batch_key),
                "--sample-meta-csv",
                str(split_meta_csv),
                "--transform-mode",
                "flowkit_biex",
                "--out-pkl",
                str(pdf_pkl),
            ]
            out_pdf = self._run_cli_step(cmd_pdf, "Step 2/3: Building pdfDf_fmo.pkl...")
            step_outputs.append("fcsToPDF:\n" + "\n".join(out_pdf.splitlines()[-8:]))

            # Step 3: run classification.
            cmd_cls = [
                sys.executable,
                str(hdf_cls),
                "--pdf-pkl",
                str(pdf_pkl),
                "--benchmark-xlsx",
                str(benchmark_xlsx),
                "--out-csv",
                str(final_csv),
                "--training-csv",
                str(training_csv),
                "--model-artifact",
                str(model_artifact),
            ]
            cmd_cls.extend(self._classification_cli_args())
            out_cls = self._run_cli_step(cmd_cls, "Step 3/3: Running HDF classification...")
            step_outputs.append("HDFtoClassification:\n" + "\n".join(out_cls.splitlines()[-8:]))

            self._set_status(f"End-to-end pipeline finished: {run_dir}")
            messagebox.showinfo(
                "Pipeline completed",
                "End-to-end pipeline completed successfully.\n\n"
                f"Run folder:\n{run_dir}\n\n"
                f"Gated FCS folder:\n{gated_dir}\n\n"
                f"Final classification CSV:\n{final_csv}\n\n"
                + "\n\n".join(step_outputs),
            )
        except Exception as e:
            msg = str(e)
            if "Could not locate a training batch" in msg:
                msg += (
                    "\n\nHint: HDFtoClassification requires a training batch named "
                    "'CD1-10' or 'CD1-CD10'. Include at least one of those batches in the exported split files."
                )
            if "Training table is empty after dropping unlabeled pairs" in msg:
                msg += (
                    "\n\nHint: the KDE CellType/Marker names did not match training labels in CD1-10.xlsx. "
                    "Use canonical names (e.g., Classical / NonClassical / Transitional, CD1a..CD10) "
                    "or marker names without clone/suffix text."
                )
            messagebox.showerror("Pipeline failed", msg)
            self._set_status("End-to-end pipeline failed.")

    def run_classification_from_existing_kde(self) -> None:
        """
        Classification-only workflow for rapid iteration:
          - Reuse an existing pdfDf_fmo*.pkl
          - Run HDFtoClassification.py
          - Write outputs into a timestamped run folder
        """
        hdf_cls = Path(__file__).with_name("HDFtoClassification.py")
        if not hdf_cls.exists():
            messagebox.showerror("Missing script", f"Classification script not found:\n{hdf_cls}")
            return

        initial_pdf_dir_path = Path.cwd() / "output"
        if not initial_pdf_dir_path.exists():
            initial_pdf_dir_path = Path.cwd()
        initial_pdf_dir = str(initial_pdf_dir_path)
        picked_pdf = filedialog.askopenfilename(
            title="Select Existing KDE Pickle (pdfDf_fmo*.pkl)",
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")],
            initialdir=initial_pdf_dir,
        )
        if not picked_pdf:
            return

        use_existing_model = messagebox.askyesnocancel(
            "Classifier Source",
            "Do you want to use an existing trained classifier artifact (.joblib)?\n\n"
            "Yes: Load an existing model and skip CD1-10 retraining.\n"
            "No: Train a new model using the class/density reference workbook.",
        )
        if use_existing_model is None:
            self._set_status("Classification-only run cancelled.")
            return

        benchmark_xlsx: Optional[Path] = None
        loaded_model_artifact: Optional[Path] = None
        if use_existing_model:
            picked_model = self._prompt_pretrained_classifier_file()
            if not picked_model:
                self._set_status("Classification-only run cancelled.")
                return
            loaded_model_artifact = Path(picked_model)
        else:
            picked_benchmark = self._prompt_class_density_reference_file()
            if not picked_benchmark:
                self._set_status("Classification-only run cancelled.")
                return
            benchmark_xlsx = Path(picked_benchmark)

        initial_out = str(Path.cwd() / "output")
        out_root = filedialog.askdirectory(
            title="Select Output Folder For Classification-Only Run",
            initialdir=initial_out,
        )
        if not out_root:
            return

        run_dir = Path(out_root) / f"classification_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        final_csv = run_dir / "cellTypeSpecificClassDensities_final.csv"
        training_csv = run_dir / "patrickTrainingData.csv"
        model_artifact = run_dir / "hdf_classifier.joblib"

        try:
            cmd = [
                sys.executable,
                str(hdf_cls),
                "--pdf-pkl",
                str(picked_pdf),
                "--out-csv",
                str(final_csv),
                "--training-csv",
                str(training_csv),
                "--model-artifact",
                str(model_artifact),
            ]
            if loaded_model_artifact is not None:
                cmd.extend(["--load-model-artifact", str(loaded_model_artifact)])
            else:
                cmd.extend(["--benchmark-xlsx", str(benchmark_xlsx)])
            cmd.extend(self._classification_cli_args())
            out = self._run_cli_step(cmd, "Running HDF classification from existing KDE...")
            tail = "\n".join(out.splitlines()[-12:]) if out else ""
            self._set_status(f"Classification-only run finished: {run_dir}")
            messagebox.showinfo(
                "Classification completed",
                "Classification run completed successfully.\n\n"
                f"KDE pickle:\n{picked_pdf}\n\n"
                f"Classifier source:\n{loaded_model_artifact if loaded_model_artifact is not None else benchmark_xlsx}\n\n"
                f"Run folder:\n{run_dir}\n\n"
                f"Final CSV:\n{final_csv}\n\n"
                + tail,
            )
        except Exception as e:
            msg = str(e)
            if loaded_model_artifact is None and "Could not locate a training batch" in msg:
                msg += (
                    "\n\nHint: HDFtoClassification requires a training batch named "
                    "'CD1-10' or 'CD1-CD10' in the selected KDE pickle."
                )
            if loaded_model_artifact is None and "Training table is empty after dropping unlabeled pairs" in msg:
                msg += (
                    "\n\nHint: the KDE CellType/Marker names did not match training labels in CD1-10.xlsx. "
                    "Use canonical names (e.g., Classical / NonClassical / Transitional, CD1a..CD10) "
                    "or marker names without clone/suffix text."
                )
            messagebox.showerror("Classification failed", msg)
            self._set_status("Classification-only run failed.")

    # ---------- Session save/load ----------

    def save_session(self) -> None:
        initialfile = "gate_sample_session.json"
        path = filedialog.asksaveasfilename(
            title="Save session",
            defaultextension=".json",
            initialfile=initialfile,
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not path:
            return

        try:
            session = self._build_session_payload()
            Path(path).write_text(json.dumps(session, indent=2, sort_keys=True), encoding="utf-8")
            self._set_status(f"Saved session: {path}")
        except Exception as e:
            messagebox.showerror("Save failed", str(e))
            self._set_status("Failed to save session.")

    def _build_session_payload(self) -> Dict[str, Any]:
        gate_sel = self._selected_gate_zids()
        sample_sel = self._selected_sample_paths()

        session = {
            "version": self.APP_VERSION,
            "saved_at_unix": int(time.time()),
            "gates_csv_path": self.gates_csv_path,
            "samples_root": self.samples_root,
            "wtml_path": self.wtml_path,
            "selected_gate_zids": gate_sel,
            "selected_sample_paths": sample_sel,
            "assignments": { sp: sorted(list(gset)) for sp, gset in self.assignments.items() },
            "gate_export": self.gate_export,
            "sample_export": self.sample_export,
            "remove_clone_default": bool(self._remove_clone_default),
            "classification_settings": self.classification_settings,
            "class_density_reference_path": self.class_density_reference_path,
            "pretrained_classifier_path": self.pretrained_classifier_path,
        }
        return session

    def load_session(self) -> None:
        path = filedialog.askopenfilename(
            title="Load session",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not path:
            return

        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_session_payload(data)
            self._set_status(f"Loaded session: {path}")
        except Exception as e:
            messagebox.showerror("Load failed", str(e))
            self._set_status("Failed to load session.")

    def _merge_gate_export_settings(self, saved: Any) -> None:
        if not isinstance(saved, dict):
            return
        for zid, meta in saved.items():
            zid = str(zid)
            if zid not in self.gates_by_zid:
                continue
            if not isinstance(meta, dict):
                continue
            exportable = bool(meta.get("exportable", False))
            export_name = str(meta.get("export_name", "")).strip()
            if not export_name:
                export_name = self.gates_by_zid[zid].name
            self.gate_export[zid] = {"exportable": exportable, "export_name": export_name}
        self._refresh_gate_tree_texts()

    def _merge_sample_export_settings(self, saved: Any) -> None:
        if not isinstance(saved, dict):
            return
        valid_samples = set(self.sample_item_by_path.keys()) if self.sample_item_by_path else None
        for sp, meta in saved.items():
            sp_str = str(sp)
            if not sp_str:
                continue
            if valid_samples is not None and sp_str not in valid_samples:
                continue
            if isinstance(meta, dict):
                export_name = str(meta.get("export_name", "")).strip()
            else:
                export_name = str(meta).strip()
            if not export_name:
                continue
            self.sample_export[sp_str] = {"export_name": export_name}

    def _merge_classification_settings(self, saved: Any) -> None:
        if not isinstance(saved, dict):
            return
        cur = self._default_classification_settings()
        cur.update(self.classification_settings or {})
        for k in cur.keys():
            if k in saved:
                cur[k] = saved[k]

        try:
            cur["k_folds"] = max(2, int(cur["k_folds"]))
            cur["left_tail_ratio_2sd_threshold"] = float(cur["left_tail_ratio_2sd_threshold"])
            cur["q95_low_threshold"] = float(cur["q95_low_threshold"])
            cur["q95_int_threshold"] = float(cur["q95_int_threshold"])
            cur["logreg_max_iter"] = max(1, int(cur["logreg_max_iter"]))
            cur["logreg_solver"] = str(cur["logreg_solver"]).strip() or "lbfgs"
            cur["include_nonclassical_cd9"] = bool(cur["include_nonclassical_cd9"])
            if cur["q95_int_threshold"] < cur["q95_low_threshold"]:
                cur["q95_int_threshold"] = cur["q95_low_threshold"]
        except Exception:
            cur = self._default_classification_settings()
        self.classification_settings = cur

    def _apply_session_payload(self, data: Dict[str, Any]) -> None:
        gates_csv = str(data.get("gates_csv_path") or "")
        samples_root = str(data.get("samples_root") or "")
        wtml_path = str(data.get("wtml_path") or "")

        # Load gates/samples if paths exist
        if gates_csv and Path(gates_csv).exists():
            self._load_gates_from_path(gates_csv)
        if samples_root and Path(samples_root).exists():
            self._load_samples_from_root(samples_root)
        if wtml_path and Path(wtml_path).exists():
            self.wtml_path = wtml_path
        self._remove_clone_default = bool(data.get("remove_clone_default", self._remove_clone_default))
        self._merge_gate_export_settings(data.get("gate_export"))
        self._merge_sample_export_settings(data.get("sample_export"))
        self._merge_classification_settings(data.get("classification_settings"))
        ref_path = str(data.get("class_density_reference_path") or "").strip()
        if ref_path:
            self.class_density_reference_path = ref_path
        pretrained_path = str(data.get("pretrained_classifier_path") or "").strip()
        if pretrained_path:
            self.pretrained_classifier_path = pretrained_path

        # Restore assignments
        self.assignments.clear()
        assn = data.get("assignments") or {}
        if isinstance(assn, dict):
            valid_gates = set(self.gates_by_zid.keys()) if self.gates_by_zid else None
            valid_samples = set(self.sample_item_by_path.keys()) if self.sample_item_by_path else None
            for sp, gz_list in assn.items():
                if not sp:
                    continue
                if not isinstance(gz_list, list):
                    continue
                sp_str = str(sp)
                if valid_samples is not None and sp_str not in valid_samples:
                    continue
                zset = set(str(x) for x in gz_list if str(x))
                if valid_gates is not None:
                    zset = set(z for z in zset if z in valid_gates)
                if zset:
                    self.assignments[sp_str] = zset

        # Restore selections (best-effort)
        sel_gates = data.get("selected_gate_zids") or []
        sel_samples = data.get("selected_sample_paths") or []
        if isinstance(sel_gates, list):
            self._restore_gate_selection([str(x) for x in sel_gates if str(x)])
        if isinstance(sel_samples, list):
            self._restore_sample_selection([str(x) for x in sel_samples if str(x)])

        self.refresh_assignment_view()

    def _restore_gate_selection(self, zids: List[str]) -> None:
        # clear current checks
        self.gate_tree.uncheck_all()
        for zid in zids:
            item = self.gate_item_by_zid.get(zid)
            if item:
                self.gate_tree.set_item_state(item, CheckboxTree.STATE_CHECKED, propagate_children=False, update_parents=True)

    def _restore_sample_selection(self, sample_paths: List[str]) -> None:
        self.sample_tree.uncheck_all()
        for sp in sample_paths:
            item = self.sample_item_by_path.get(sp)
            if item:
                self.sample_tree.set_item_state(item, CheckboxTree.STATE_CHECKED, propagate_children=False, update_parents=True)

    # ---------- About ----------

    def show_about(self) -> None:
        msg = (
            "Gate ↔ Sample Mapper\n\n"
            "Select gates (left) and samples (right), then Assign.\n"
            "Use Export to write a mapping file.\n\n"
            f"Version: {self.APP_VERSION}"
        )
        messagebox.showinfo("About", msg)


# -----------------------------
# Main
# -----------------------------

def main() -> int:
    root = tk.Tk()
    # nicer default theme where available
    try:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass

    app = GateSampleMapperApp(root)

    # convenience: auto-load the provided example CSV if present AND no args
    # (won't block, just attempts)
    if len(sys.argv) >= 2:
        # allow optional CLI args:
        #   arg1 = gates_csv
        #   arg2 = samples_root
        gates_csv = sys.argv[1]
        try:
            if gates_csv and Path(gates_csv).exists():
                app._load_gates_from_path(gates_csv)
        except Exception:
            pass
        if len(sys.argv) >= 3:
            samples_root = sys.argv[2]
            try:
                if samples_root and Path(samples_root).exists():
                    app._load_samples_from_root(samples_root)
            except Exception:
                pass
    # No auto-loading by default: user explicitly chooses Parse WTML or Load Gates CSV.

    root.geometry("1200x800")
    root.minsize(900, 600)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
