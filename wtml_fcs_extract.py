#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
wtml_fcs_extract.py

Extract (not apply) all relevant parameters from:
  - Cytek SpectroFlo Worksheet Template .WTML (DataContract XML)
  - FCS file metadata (.fcs)

Outputs:
  - JSON manifest containing:
      * FCS metadata: header offsets, TEXT kv, parameter table, channel names/ranges
      * WTML: gate tree with resolved refs, gate types, gate parameters, geometry
      * Plot metadata: per-plot ranges, XR/YR values, biex scale modes if present
      * Dependency graph for NOT and Logical gates
      * Mapping WTML DataIndex -> FCS channel name / range

  - CSV: one row per gate node (flattened summary)

Notes:
  - This script focuses on reliable extraction and graph reconstruction.
  - It does NOT attempt to reproduce SpectroFlo transforms or apply gates.
  - The WTML schema is not publicly stable; this extractor is intentionally robust:
      * uses local-name() matching
      * resolves z:Id / z:Ref
      * dumps unknown subtrees verbatim into JSON-friendly dicts

Usage:
  python wtml_fcs_extract.py \
    --wtml "/mnt/data/Antigen Density Template Rev 3 2 11 2025.WTML" \
    --fcs  "/mnt/data/CD2.fcs" \
    --outdir "/mnt/data/extract_out" \
    --prefix "CD2"

Optional:
  --sample-stats N      # compute per-channel stats using up to N events (DATATYPE=F only)
  --max-gates N         # safety cap for traversal
"""

import argparse
import base64
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Prefer lxml for XPath local-name(); fallback to xml.etree (limited)
try:
    from lxml import etree as ET  # type: ignore
    HAS_LXML = True
except Exception:
    import xml.etree.ElementTree as ET  # type: ignore
    HAS_LXML = False


# -----------------------------------------------------------------------------
# Utility
# -----------------------------------------------------------------------------

WTML_Z_NS = "http://schemas.microsoft.com/2003/10/Serialization/"
WTML_XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"

def _lname(tag: str) -> str:
    if tag is None:
        return ""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag

def sanitize(s: str, repl: str = "_") -> str:
    if s is None:
        return "Unnamed"
    s = str(s).strip()
    s = re.sub(r"[\/\\\:\*\?\"\<\>\|\n\r\t]+", repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or "Unnamed"

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(str(x).strip())
    except Exception:
        return default

def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(str(x).strip())
    except Exception:
        return default


# -----------------------------------------------------------------------------
# FCS extraction (metadata + optional sampling stats)
# -----------------------------------------------------------------------------

def read_fcs_text_segment(filepath: str) -> Dict[str, Any]:
    """
    Read 58-byte FCS header and TEXT segment into kv dict.
    Works for FCS3.x exports (common for modern cytometers).
    """
    with open(filepath, "rb") as f:
        header = f.read(58)
        if len(header) < 58:
            raise ValueError("File too small to be an FCS file (missing 58-byte header).")

        version = header[:6].decode("ascii", errors="replace")

        text_start = safe_int(header[10:18].decode("ascii", errors="replace"), 0)
        text_end   = safe_int(header[18:26].decode("ascii", errors="replace"), 0)
        data_start = safe_int(header[26:34].decode("ascii", errors="replace"), 0)
        data_end   = safe_int(header[34:42].decode("ascii", errors="replace"), 0)

        # TEXT
        f.seek(text_start)
        text_bytes = f.read(text_end - text_start + 1)

    if not text_bytes:
        raise ValueError("Failed to read TEXT segment (empty).")

    delim = text_bytes[:1].decode("latin1")
    text_str = text_bytes.decode("latin1", errors="replace")
    parts = text_str.split(delim)
    if parts and parts[0] == "":
        parts = parts[1:]

    kv: Dict[str, str] = {}
    for i in range(0, len(parts) - 1, 2):
        k = parts[i]
        v = parts[i + 1]
        kv[k] = v

    # If header uses 0 offsets, trust TEXT segment keys
    if data_start == 0 and "$BEGINDATA" in kv:
        data_start = safe_int(kv["$BEGINDATA"], 0)
    if data_end == 0 and "$ENDDATA" in kv:
        data_end = safe_int(kv["$ENDDATA"], 0)

    return {
        "version": version,
        "text_start": text_start,
        "text_end": text_end,
        "data_start": data_start,
        "data_end": data_end,
        "delimiter": delim,
        "kv": kv,
    }

def fcs_param_table(kv: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Build a parameter table from $Pn* fields.
    """
    par = safe_int(kv.get("$PAR"), 0)
    out: List[Dict[str, Any]] = []
    for i in range(1, par + 1):
        out.append({
            "i": i,
            "P{i}N".format(i=i): kv.get(f"$P{i}N"),
            "P{i}S".format(i=i): kv.get(f"$P{i}S"),
            "P{i}R".format(i=i): safe_int(kv.get(f"$P{i}R"), 0),
            "P{i}B".format(i=i): safe_int(kv.get(f"$P{i}B"), 0),
            "P{i}E".format(i=i): kv.get(f"$P{i}E"),
            "P{i}G".format(i=i): kv.get(f"$P{i}G"),
        })
    return out

def fcs_channel_names(kv: Dict[str, str]) -> List[str]:
    """
    Returns a list of channel names in column order (0-based index corresponds to DataIndex in WTML).
    Typically uses $PnN as primary.
    """
    par = safe_int(kv.get("$PAR"), 0)
    names: List[str] = []
    for i in range(1, par + 1):
        names.append(kv.get(f"$P{i}N") or f"P{i}")
    return names

def fcs_channel_ranges(kv: Dict[str, str]) -> List[int]:
    """
    Returns a list of $PnR values (range) per channel in column order.
    """
    par = safe_int(kv.get("$PAR"), 0)
    ranges: List[int] = []
    for i in range(1, par + 1):
        ranges.append(safe_int(kv.get(f"$P{i}R"), 0))
    return ranges

def memmap_fcs_data_float32(filepath: str, info: Dict[str, Any]) -> np.memmap:
    """
    Memmap DATATYPE=F float32 list-mode data as (TOT, PAR).
    """
    kv = info["kv"]
    tot = safe_int(kv.get("$TOT"), 0)
    par = safe_int(kv.get("$PAR"), 0)
    datatype = str(kv.get("$DATATYPE", "F")).strip()
    byteord = str(kv.get("$BYTEORD", "1,2,3,4")).strip()

    if datatype != "F":
        raise ValueError(f"memmap_fcs_data_float32 only supports DATATYPE=F, got {datatype}")

    dtype = np.dtype("<f4") if byteord == "1,2,3,4" else np.dtype(">f4")
    offset = int(info["data_start"])

    return np.memmap(filepath, dtype=dtype, mode="r", offset=offset, shape=(tot, par))

def compute_sample_stats_float32(mm: np.memmap, max_events: int = 200000) -> Dict[str, Any]:
    """
    Compute basic stats per channel on up to max_events events.
    """
    n = mm.shape[0]
    take = min(n, max_events)
    if take <= 0:
        return {"max_events": max_events, "used_events": 0, "per_channel": []}

    # Sample evenly across file to reduce bias (cheap)
    idx = np.linspace(0, n - 1, take, dtype=np.int64)
    X = np.asarray(mm[idx, :], dtype=np.float64)

    per_ch = []
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            per_ch.append({"min": None, "max": None, "mean": None, "p01": None, "p50": None, "p99": None})
            continue
        per_ch.append({
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "mean": float(np.mean(col)),
            "p01": float(np.quantile(col, 0.01)),
            "p50": float(np.quantile(col, 0.50)),
            "p99": float(np.quantile(col, 0.99)),
        })

    return {"max_events": int(max_events), "used_events": int(take), "per_channel": per_ch}


# -----------------------------------------------------------------------------
# WTML extraction (robust DataContract XML graph parsing)
# -----------------------------------------------------------------------------

@dataclass
class WTMLGateParam:
    data_index: Optional[int] = None
    fluorochrome: Optional[str] = None
    label: Optional[str] = None
    is_scatter: Optional[bool] = None
    signal_type: Optional[str] = None
    data_min: Optional[float] = None
    data_max: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict)

@dataclass
class WTMLGateGeometry:
    vertices: List[Tuple[float, float]] = field(default_factory=list)   # For polygon/rect (in WTML space)
    interval: Optional[Tuple[float, float]] = None                      # For interval (WTML space)
    bound: Dict[str, Any] = field(default_factory=dict)                 # For quad thresholds or unknown bound
    raw: Dict[str, Any] = field(default_factory=dict)

@dataclass
class WTMLGateNode:
    zid: Optional[str] = None
    name: str = ""
    xsi_type: Optional[str] = None
    kind: str = ""                      # normalized "Polygon", "Rect", "Interval", "Quad", "Not", "Logical", "Unknown"
    parent_zid: Optional[str] = None
    children_zids: List[str] = field(default_factory=list)

    params: List[WTMLGateParam] = field(default_factory=list)
    geom: WTMLGateGeometry = field(default_factory=WTMLGateGeometry)

    # Logical/Not dependencies:
    depending_gate_zid: Optional[str] = None
    depending_gate_name: Optional[str] = None

    logical_items: List[Dict[str, Any]] = field(default_factory=list)

    # Convenience derived mapping (filled later using FCS)
    data_indices: List[int] = field(default_factory=list)
    fcs_channels: List[str] = field(default_factory=list)
    axis_scales: List[str] = field(default_factory=list)               # one scale per gate axis (if available)
    xr_value: Optional[float] = None                                   # WTML gate display transform X parameter
    yr_value: Optional[float] = None                                   # WTML gate display transform Y parameter
    quad_region: Optional[str] = None                                  # For quad children: lower_left/lower_right/upper_left/upper_right
    plot_xrv: Optional[float] = None                                   # PlotDesc XRValue mapped by gate name
    plot_yrv: Optional[float] = None                                   # PlotDesc YRValue mapped by gate name

    # Raw dump (kept small; useful when schema changes)
    raw_fields: Dict[str, Any] = field(default_factory=dict)

@dataclass
class WTMLPlotDesc:
    plot_gate_name: Optional[str] = None
    xrv: Optional[float] = None
    yrv: Optional[float] = None
    range_x: Optional[Tuple[Optional[float], Optional[float]]] = None
    range_y: Optional[Tuple[Optional[float], Optional[float]]] = None
    biex_mode_x: Optional[str] = None
    biex_mode_y: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

class WTMLExtractor:
    def __init__(self, wtml_path: str):
        self.wtml_path = wtml_path
        self.tree = None
        self.root = None
        self.id_map: Dict[str, Any] = {}

    # ---- XML parsing / helpers ----

    def parse(self) -> None:
        if HAS_LXML:
            parser = ET.XMLParser(recover=True, huge_tree=True)
            self.tree = ET.parse(self.wtml_path, parser)
            self.root = self.tree.getroot()
        else:
            self.tree = ET.parse(self.wtml_path)
            self.root = self.tree.getroot()

        self._build_id_map()

    def _build_id_map(self) -> None:
        if self.root is None:
            raise RuntimeError("WTML not parsed. Call parse() first.")
        self.id_map = {}
        # Iterate all elements and index those with z:Id
        for el in self.root.iter():
            zid = el.attrib.get(f"{{{WTML_Z_NS}}}Id")
            if zid:
                self.id_map[zid] = el

    def resolve(self, el: Any) -> Any:
        if el is None:
            return None
        ref = el.attrib.get(f"{{{WTML_Z_NS}}}Ref")
        if ref:
            return self.id_map.get(ref, el)
        return el

    def xpath(self, el: Any, expr: str) -> List[Any]:
        if el is None:
            return []
        if HAS_LXML:
            return el.xpath(expr)
        # minimal fallback: no XPath. We'll support only very limited patterns if needed.
        raise RuntimeError("XPath requires lxml. Install lxml for robust WTML extraction.")

    def child(self, el: Any, lname: str) -> Optional[Any]:
        el = self.resolve(el)
        if el is None:
            return None
        if HAS_LXML:
            res = el.xpath(f"./*[local-name()='{lname}']")
            return self.resolve(res[0]) if res else None
        # fallback
        for c in list(el):
            if _lname(c.tag) == lname:
                return self.resolve(c)
        return None

    def children(self, el: Any, lname: str) -> List[Any]:
        el = self.resolve(el)
        if el is None:
            return []
        if HAS_LXML:
            res = el.xpath(f"./*[local-name()='{lname}']")
            return [self.resolve(x) for x in res]
        out = []
        for c in list(el):
            if _lname(c.tag) == lname:
                out.append(self.resolve(c))
        return out

    def text(self, el: Any, lname: str, default: Optional[str] = None) -> Optional[str]:
        c = self.child(el, lname)
        if c is None:
            return default
        t = c.text
        if t is None:
            return default
        t = str(t)
        return t

    def xsi_type(self, el: Any) -> Optional[str]:
        el = self.resolve(el)
        if el is None:
            return None
        return el.attrib.get(f"{{{WTML_XSI_NS}}}type")

    def zid(self, el: Any) -> Optional[str]:
        el = self.resolve(el)
        if el is None:
            return None
        return el.attrib.get(f"{{{WTML_Z_NS}}}Id")

    # ---- WTML object extraction ----

    def find_root_gate(self) -> Any:
        """
        WTML commonly stores the root gate under a '_Root' element (GateDesc ref).
        """
        if self.root is None:
            raise RuntimeError("WTML not parsed. Call parse() first.")

        # Try a few strategies
        # 1) any element named _Root
        roots = self.xpath(self.root, ".//*[local-name()='_Root']")
        for r in roots:
            g = self.resolve(r)
            # _Root may directly be GateDesc or may contain GateDesc
            if _lname(g.tag) == "GateDesc":
                return g
            # else check for child GateDesc
            gd = self.child(g, "GateDesc")
            if gd is not None:
                return gd

        # 2) fallback: first GateDesc named "All Events"
        gds = self.xpath(self.root, ".//*[local-name()='GateDesc']")
        for gd in gds:
            nm = self.text(gd, "_Name", "")
            if (nm or "").strip() == "All Events":
                return self.resolve(gd)

        # 3) last resort: first GateDesc
        if gds:
            return self.resolve(gds[0])

        raise RuntimeError("Could not locate root GateDesc in WTML.")

    def get_subgates(self, gate_el: Any) -> List[Any]:
        """
        Standard subgates in WTML appear under _SubGates/GateDesc.

        Quad gates often have explicit quadrant child gate refs:
          _LowerLeftGate, _LowerRightGate, _UpperLeftGate, _UpperRightGate
        """
        gate_el = self.resolve(gate_el)
        if gate_el is None:
            return []

        out: List[Any] = []

        sg = self.child(gate_el, "_SubGates")
        if sg is not None and HAS_LXML:
            for gd in sg.xpath("./*[local-name()='GateDesc']"):
                out.append(self.resolve(gd))
        elif sg is not None:
            for c in list(sg):
                if _lname(c.tag) == "GateDesc":
                    out.append(self.resolve(c))

        # Quad children
        for lname in ["_LowerLeftGate", "_LowerRightGate", "_UpperLeftGate", "_UpperRightGate"]:
            c = self.child(gate_el, lname)
            if c is not None:
                out.append(self.resolve(c))

        # Deduplicate by z:Id if possible
        seen = set()
        uniq = []
        for g in out:
            z = self.zid(g) or id(g)
            if z in seen:
                continue
            seen.add(z)
            uniq.append(g)

        return uniq

    def parse_gate_parameters(self, gate_el: Any) -> List[WTMLGateParam]:
        """
        Extract _GateParameters/Parameter entries.
        Each Parameter commonly has:
          _DataIndex (int)
          _Fluorochrome (str)
          _IsScatter (bool)
          _SignalType (str/int)
        """
        params: List[WTMLGateParam] = []

        gp = self.child(gate_el, "_GateParameters")
        if gp is None:
            return params

        # Parameters are often under gp as child elements named "Parameter"
        plist: List[Any] = []
        if HAS_LXML:
            plist = gp.xpath("./*[local-name()='Parameter']")
        else:
            plist = [c for c in list(gp) if _lname(c.tag) == "Parameter"]

        for p in plist:
            p = self.resolve(p)
            di = self.text(p, "_DataIndex")
            fluor = self.text(p, "_Fluorochrome")
            label = self.text(p, "_Label")
            is_sc = self.text(p, "_IsScatter")
            sig = self.text(p, "_SignalType")
            dr = self.child(p, "_DataRange")
            dmin = None
            dmax = None
            if dr is not None:
                mn = self.child(dr, "Min")
                mx = self.child(dr, "Max")
                dmin = safe_float(mn.text, None) if (mn is not None and mn.text is not None) else None
                dmax = safe_float(mx.text, None) if (mx is not None and mx.text is not None) else None

            param = WTMLGateParam(
                data_index=safe_int(di, None) if di is not None else None,
                fluorochrome=fluor,
                label=label,
                is_scatter=(str(is_sc).strip().lower() == "true") if is_sc is not None else None,
                signal_type=sig,
                data_min=dmin,
                data_max=dmax,
                raw={}
            )

            # Keep a small raw dump of scalar subfields
            raw_scalar = {}
            for c in list(p):
                ln = _lname(c.tag)
                if ln.startswith("_") and (c.text is not None) and len(str(c.text)) <= 256:
                    raw_scalar[ln] = str(c.text)
            param.raw = raw_scalar

            params.append(param)

        return params

    def parse_parameter_scales(self, gate_el: Any) -> List[str]:
        """
        Extract per-axis scale names from _ParameterScales/Scale.
        Typical values include Linear, Logarithmic, Biexponential.
        """
        out: List[str] = []
        ps = self.child(gate_el, "_ParameterScales")
        if ps is None:
            return out

        if HAS_LXML:
            s_nodes = ps.xpath("./*[local-name()='Scale']")
        else:
            s_nodes = [c for c in list(ps) if _lname(c.tag) == "Scale"]

        for sn in s_nodes:
            rsn = self.resolve(sn)
            if rsn is None or rsn.text is None:
                continue
            t = str(rsn.text).strip()
            if t:
                out.append(t)
        return out

    def parse_vertices(self, gate_el: Any) -> List[Tuple[float, float]]:
        """
        Extract polygon/rect/interval vertices:
          _Vertices/Vertex with X and Y (sometimes lower-case), or fields named _X/_Y.
        This returns WTML coordinate space values (as stored).
        """
        verts: List[Tuple[float, float]] = []

        vv = self.child(gate_el, "_Vertices")
        if vv is None:
            return verts

        if HAS_LXML:
            vlist = vv.xpath("./*[local-name()='Vertex' or local-name()='Point']")
        else:
            vlist = [c for c in list(vv) if _lname(c.tag) in ("Vertex", "Point")]

        for v in vlist:
            v = self.resolve(v)

            # Common patterns: <X> <Y> or <_X> <_Y>
            x = self.child(v, "X") or self.child(v, "_X") or self.child(v, "_x")
            y = self.child(v, "Y") or self.child(v, "_Y") or self.child(v, "_y")

            # Some WTMLs store as <double>text</double> nested; handle both direct and nested.
            def extract_num(nel: Any) -> Optional[float]:
                if nel is None:
                    return None
                nel = self.resolve(nel)
                if nel.text and str(nel.text).strip():
                    return safe_float(nel.text, float("nan"))
                # if no direct text, try one level down
                kids = list(nel)
                if kids:
                    k0 = kids[0]
                    if k0.text and str(k0.text).strip():
                        return safe_float(k0.text, float("nan"))
                return None

            fx = extract_num(x)
            fy = extract_num(y)

            if fx is None or fy is None or (not np.isfinite(fx)) or (not np.isfinite(fy)):
                continue

            verts.append((float(fx), float(fy)))

        return verts

    def parse_bound(self, gate_el: Any) -> Dict[str, Any]:
        """
        Extract _Bound subtree (commonly present for Quad gates).
        Since schema varies, we dump as a nested dict with local-name keys.
        """
        b = self.child(gate_el, "_Bound")
        if b is None:
            return {}

        return self.dump_subtree(b, max_depth=6, max_children=50, max_text=512)

    def parse_expression_items(self, gate_el: Any) -> List[Dict[str, Any]]:
        """
        Extract logical expression items (LogicalGateDesc):
          _ExpressionItems / LogicalExpressionItem
        We dump each item as a dict of its scalar fields (plus xsi:type).
        """
        out: List[Dict[str, Any]] = []

        # Different WTML variants store logical expressions in either:
        #   1) _ExpressionItems
        #   2) Expression/ExpressionItems
        items = self.child(gate_el, "_ExpressionItems")
        if items is None:
            expr = self.child(gate_el, "Expression")
            items = self.child(expr, "ExpressionItems") if expr is not None else None
        if items is None:
            return out

        if HAS_LXML:
            ilist = items.xpath("./*")
        else:
            ilist = list(items)

        for it in ilist:
            it = self.resolve(it)
            d = {"xsi_type": self.xsi_type(it), "zid": self.zid(it)}

            op = self.text(it, "OperatorType", None)
            if op:
                d["operator"] = op

            g = self.child(it, "Gate")
            g = self.resolve(g)
            if g is not None:
                d["gate_zid"] = self.zid(g)
                d["gate_name"] = self.text(g, "_Name", None)

            gn = self.child(it, "GateName")
            gn = self.resolve(gn)
            if gn is not None:
                # resolved GateName often points to a string object
                if gn.text and str(gn.text).strip():
                    d["gate_name"] = str(gn.text).strip()

            rpn = self.child(it, "RelativeParentNames")
            if rpn is not None:
                names: List[str] = []
                if HAS_LXML:
                    str_nodes = rpn.xpath(".//*[local-name()='string']")
                else:
                    str_nodes = [x for x in rpn.iter() if _lname(x.tag) == "string"]
                for sn in str_nodes:
                    rsn = self.resolve(sn)
                    if rsn is not None and rsn.text and str(rsn.text).strip():
                        names.append(str(rsn.text).strip())
                if names:
                    d["relative_parent_names"] = names
            # capture scalar children
            for c in list(it):
                ln = _lname(c.tag)
                if c.text is None:
                    continue
                tx = str(c.text).strip()
                if not tx:
                    continue
                if len(tx) > 512:
                    tx = tx[:512] + "…"
                d[ln] = tx
            out.append(d)

        return out

    def parse_depending_gate(self, gate_el: Any) -> Tuple[Optional[str], Optional[str]]:
        """
        Extract NotGateDesc dependency:
          _DependingGate -> GateDesc ref
        Returns (depending_gate_zid, depending_gate_name)
        """
        dg = self.child(gate_el, "_DependingGate")
        dg = self.resolve(dg)
        if dg is None:
            return None, None
        return self.zid(dg), self.text(dg, "_Name", None)

    def normalize_gate_kind(self, xsi_type: Optional[str]) -> str:
        """
        Normalize WTML xsi:type strings to a simple kind label.
        """
        if not xsi_type:
            return "Unknown"

        t = xsi_type.split(":")[-1]  # strip namespace prefix like d5p1:
        if "PolygonGateDesc" in t:
            return "Polygon"
        if "RectGateDesc" in t:
            return "Rect"
        if "IntervalGateDesc" in t:
            return "Interval"
        if "QuadGateDesc" in t:
            return "Quad"
        if "NotGateDesc" in t:
            return "Not"
        if "LogicalGateDesc" in t:
            return "Logical"
        # sometimes: AllEventsGateDesc
        if "AllEventsGateDesc" in t:
            return "AllEvents"
        return "Unknown"

    def dump_subtree(self, el: Any, max_depth: int = 5, max_children: int = 50, max_text: int = 256) -> Dict[str, Any]:
        """
        Convert an XML element subtree into a JSON-friendly nested dict.
        Uses local-name tags.
        """
        el = self.resolve(el)
        if el is None:
            return {}

        def _dump(node: Any, depth: int) -> Any:
            node = self.resolve(node)
            if node is None:
                return None
            d: Dict[str, Any] = {}
            d["_tag"] = _lname(node.tag)
            zid = node.attrib.get(f"{{{WTML_Z_NS}}}Id")
            zref = node.attrib.get(f"{{{WTML_Z_NS}}}Ref")
            xsit = node.attrib.get(f"{{{WTML_XSI_NS}}}type")
            if zid:
                d["_zid"] = zid
            if zref:
                d["_zref"] = zref
            if xsit:
                d["_xsi_type"] = xsit

            txt = node.text
            if txt is not None:
                tx = str(txt).strip()
                if tx:
                    if len(tx) > max_text:
                        tx = tx[:max_text] + "…"
                    d["_text"] = tx

            if depth >= max_depth:
                return d

            kids = list(node)
            if kids:
                d["_children"] = []
                for k in kids[:max_children]:
                    d["_children"].append(_dump(k, depth + 1))
                if len(kids) > max_children:
                    d["_children"].append({"_tag": "_TRUNCATED_", "_text": f"{len(kids) - max_children} more children"})
            return d

        return _dump(el, 0)

    def extract_plots(self) -> List[WTMLPlotDesc]:
        """
        Extract PlotDesc entries with key plot metadata.
        PlotDesc often includes:
          _PlotGate -> GateDesc
          _XRValue, _YRValue
          _RangeX (Min/Max), _RangeY (Min/Max)
          _BiexponentialScaleModeX/Y
        """
        if self.root is None:
            raise RuntimeError("WTML not parsed. Call parse() first.")

        plots: List[WTMLPlotDesc] = []
        plot_elems = self.xpath(self.root, ".//*[local-name()='PlotDesc']")

        for pd in plot_elems:
            pd = self.resolve(pd)

            pg = self.child(pd, "_PlotGate")
            pg = self.resolve(pg)
            plot_gate_name = self.text(pg, "_Name", None) if pg is not None else None

            xrv = safe_float(self.text(pd, "_XRValue", None), None) if self.text(pd, "_XRValue", None) is not None else None
            yrv = safe_float(self.text(pd, "_YRValue", None), None) if self.text(pd, "_YRValue", None) is not None else None

            def parse_range(rr_el: Any) -> Optional[Tuple[Optional[float], Optional[float]]]:
                rr_el = self.resolve(rr_el)
                if rr_el is None:
                    return None
                mn = self.child(rr_el, "Min")
                mx = self.child(rr_el, "Max")
                mnv = safe_float(mn.text, None) if (mn is not None and mn.text is not None) else None
                mxv = safe_float(mx.text, None) if (mx is not None and mx.text is not None) else None
                return (mnv, mxv)

            rx = parse_range(self.child(pd, "_RangeX"))
            ry = parse_range(self.child(pd, "_RangeY"))

            bmx = self.text(pd, "_BiexponentialScaleModeX", None)
            bmy = self.text(pd, "_BiexponentialScaleModeY", None)

            plots.append(WTMLPlotDesc(
                plot_gate_name=plot_gate_name,
                xrv=xrv,
                yrv=yrv,
                range_x=rx,
                range_y=ry,
                biex_mode_x=bmx,
                biex_mode_y=bmy,
                raw={}
            ))

        return plots

    def extract_gate_graph(self, max_gates: int = 20000) -> Tuple[str, Dict[str, WTMLGateNode]]:
        """
        Walk the gate tree from root and build GateNode dict keyed by z:Id.
        Returns (root_zid, nodes_by_zid).
        """
        root_gate = self.find_root_gate()
        root_gate = self.resolve(root_gate)
        rzid = self.zid(root_gate)
        if rzid is None:
            raise RuntimeError("Root gate has no z:Id; cannot build stable graph keys.")

        nodes: Dict[str, WTMLGateNode] = {}
        quad_child_region: Dict[str, str] = {}

        stack: List[Tuple[Any, Optional[str]]] = [(root_gate, None)]
        visited = 0

        while stack:
            el, parent_z = stack.pop()
            el = self.resolve(el)
            if el is None:
                continue

            zid = self.zid(el)
            if zid is None:
                # skip unkeyed gates
                continue

            if zid in nodes:
                # update parent info if missing
                if parent_z and nodes[zid].parent_zid is None:
                    nodes[zid].parent_zid = parent_z
                if (nodes[zid].quad_region is None) and (zid in quad_child_region):
                    nodes[zid].quad_region = quad_child_region[zid]
                continue

            visited += 1
            if visited > max_gates:
                raise RuntimeError(f"Exceeded max_gates={max_gates}. WTML may contain cycles or unexpected structure.")

            nm = self.text(el, "_Name", "") or ""
            xsit = self.xsi_type(el)
            kind = self.normalize_gate_kind(xsit)

            node = WTMLGateNode(
                zid=zid,
                name=nm,
                xsi_type=xsit,
                kind=kind,
                parent_zid=parent_z,
                children_zids=[],
                params=[],
                geom=WTMLGateGeometry(),
                depending_gate_zid=None,
                depending_gate_name=None,
                logical_items=[],
                raw_fields={}
            )
            node.quad_region = quad_child_region.get(zid)

            # Extract parameters & geometry
            params = self.parse_gate_parameters(el)
            node.params = params
            node.data_indices = [p.data_index for p in params if p.data_index is not None]
            node.axis_scales = self.parse_parameter_scales(el)
            xrv = self.text(el, "_XRValue", None)
            yrv = self.text(el, "_YRValue", None)
            node.xr_value = safe_float(xrv, None) if xrv is not None else None
            node.yr_value = safe_float(yrv, None) if yrv is not None else None

            # Geometry varies by kind
            if kind in ("Polygon", "Rect", "Interval", "AllEvents", "Unknown", "Quad", "Not", "Logical"):
                verts = self.parse_vertices(el)
                if verts:
                    node.geom.vertices = verts

                # Interval often uses two vertices; capture as interval if possible
                if kind == "Interval" and len(verts) >= 2:
                    x0 = float(verts[0][0])
                    x1 = float(verts[1][0])
                    node.geom.interval = (min(x0, x1), max(x0, x1))

                # Quad has bound
                if kind == "Quad":
                    node.geom.bound = self.parse_bound(el)

            # Not gate dependency
            if kind == "Not":
                dz, dn = self.parse_depending_gate(el)
                node.depending_gate_zid = dz
                node.depending_gate_name = dn

            # Logical gate expression items
            if kind == "Logical":
                node.logical_items = self.parse_expression_items(el)

            # Keep a small raw dump of interesting scalar fields
            raw_scalar = {}
            for c in list(el):
                ln = _lname(c.tag)
                if not ln.startswith("_"):
                    continue
                if c.text is None:
                    continue
                tx = str(c.text).strip()
                if not tx:
                    continue
                if len(tx) > 512:
                    tx = tx[:512] + "…"
                raw_scalar[ln] = tx
            node.raw_fields = raw_scalar

            nodes[zid] = node

            # Traverse children
            if kind == "Quad":
                for lname, region in [
                    ("_LowerLeftGate", "lower_left"),
                    ("_LowerRightGate", "lower_right"),
                    ("_UpperLeftGate", "upper_left"),
                    ("_UpperRightGate", "upper_right"),
                ]:
                    qg = self.child(el, lname)
                    qg = self.resolve(qg)
                    if qg is None:
                        continue
                    qz = self.zid(qg)
                    if qz:
                        quad_child_region[qz] = region

            kids = self.get_subgates(el)
            for k in kids:
                kz = self.zid(k)
                if kz is None:
                    continue
                node.children_zids.append(kz)
                stack.append((k, zid))

        return rzid, nodes


# -----------------------------------------------------------------------------
# Manifest building + CSV export
# -----------------------------------------------------------------------------

def build_dataindex_to_channel(fcs_kv: Dict[str, str]) -> Dict[int, Dict[str, Any]]:
    names = fcs_channel_names(fcs_kv)
    ranges = fcs_channel_ranges(fcs_kv)
    out: Dict[int, Dict[str, Any]] = {}
    for idx0, nm in enumerate(names):
        out[idx0] = {
            "index0": idx0,
            "P": idx0 + 1,
            "name": nm,
            "range": ranges[idx0] if idx0 < len(ranges) else None,
            "PnS": fcs_kv.get(f"$P{idx0+1}S"),
            "PnN": fcs_kv.get(f"$P{idx0+1}N"),
        }
    return out

def attach_fcs_mapping_to_nodes(nodes: Dict[str, WTMLGateNode], idx_map: Dict[int, Dict[str, Any]]) -> None:
    for z, n in nodes.items():
        chans = []
        for di in n.data_indices:
            if di in idx_map:
                chans.append(idx_map[di]["name"])
            else:
                chans.append(f"UNKNOWN_DI_{di}")
        n.fcs_channels = chans

def nodes_to_csv_rows(nodes: Dict[str, WTMLGateNode], root_zid: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for zid, n in nodes.items():
        rows.append({
            "zid": zid,
            "name": n.name,
            "kind": n.kind,
            "xsi_type": n.xsi_type,
            "parent_zid": n.parent_zid,
            "n_children": len(n.children_zids),
            "data_indices": ",".join(str(x) for x in n.data_indices),
            "fcs_channels": ",".join(n.fcs_channels),
            "n_vertices": len(n.geom.vertices),
            "interval": (f"{n.geom.interval[0]},{n.geom.interval[1]}" if n.geom.interval else ""),
            "depending_gate_zid": n.depending_gate_zid or "",
            "depending_gate_name": n.depending_gate_name or "",
            "n_logical_items": len(n.logical_items),
            "axis_scales": ",".join(n.axis_scales),
            "xr_value": n.xr_value if n.xr_value is not None else "",
            "yr_value": n.yr_value if n.yr_value is not None else "",
            "is_root": "true" if zid == root_zid else "false",
        })
    return rows

def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def plots_to_dict_list(plots: List[WTMLPlotDesc]) -> List[Dict[str, Any]]:
    out = []
    for p in plots:
        out.append({
            "plot_gate_name": p.plot_gate_name,
            "xrv": p.xrv,
            "yrv": p.yrv,
            "range_x": list(p.range_x) if p.range_x is not None else None,
            "range_y": list(p.range_y) if p.range_y is not None else None,
            "biex_mode_x": p.biex_mode_x,
            "biex_mode_y": p.biex_mode_y,
        })
    return out

def node_to_jsonable(n: WTMLGateNode) -> Dict[str, Any]:
    return {
        "zid": n.zid,
        "name": n.name,
        "xsi_type": n.xsi_type,
        "kind": n.kind,
        "parent_zid": n.parent_zid,
        "children_zids": n.children_zids,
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
            } for p in n.params
        ],
        "geom": {
            "vertices": [[float(x), float(y)] for (x, y) in n.geom.vertices],
            "interval": [float(n.geom.interval[0]), float(n.geom.interval[1])] if n.geom.interval else None,
            "bound": n.geom.bound,
            "raw": n.geom.raw,
        },
        "depending_gate": {
            "zid": n.depending_gate_zid,
            "name": n.depending_gate_name,
        } if (n.depending_gate_zid or n.depending_gate_name) else None,
        "logical_items": n.logical_items,
        "data_indices": n.data_indices,
        "fcs_channels": n.fcs_channels,
        "axis_scales": n.axis_scales,
        "xr_value": n.xr_value,
        "yr_value": n.yr_value,
        "quad_region": n.quad_region,
        "plot_xrv": n.plot_xrv,
        "plot_yrv": n.plot_yrv,
        "raw_fields": n.raw_fields,
    }

def build_manifest(
    wtml_path: str,
    fcs_path: str,
    outdir: str,
    prefix: str,
    sample_stats: int = 0,
    max_gates: int = 20000,
) -> Dict[str, Any]:
    ensure_dir(outdir)

    # FCS
    fcs_info = read_fcs_text_segment(fcs_path)
    fcs_kv = fcs_info["kv"]
    fcs_params = fcs_param_table(fcs_kv)
    idx_map = build_dataindex_to_channel(fcs_kv)

    fcs_stats = None
    if sample_stats and sample_stats > 0:
        try:
            mm = memmap_fcs_data_float32(fcs_path, fcs_info)
            fcs_stats = compute_sample_stats_float32(mm, max_events=sample_stats)
        except Exception as e:
            fcs_stats = {"error": str(e), "max_events": int(sample_stats)}

    # WTML
    wx = WTMLExtractor(wtml_path)
    wx.parse()
    root_zid, nodes = wx.extract_gate_graph(max_gates=max_gates)
    plots = wx.extract_plots()

    attach_fcs_mapping_to_nodes(nodes, idx_map)

    manifest = {
        "inputs": {
            "wtml_path": os.path.abspath(wtml_path),
            "fcs_path": os.path.abspath(fcs_path),
        },
        "fcs": {
            "header": {
                "version": fcs_info["version"],
                "text_start": fcs_info["text_start"],
                "text_end": fcs_info["text_end"],
                "data_start": fcs_info["data_start"],
                "data_end": fcs_info["data_end"],
                "delimiter": fcs_info["delimiter"],
            },
            "kv": fcs_kv,  # full TEXT segment kv; useful for downstream tooling
            "params": fcs_params,
            "dataindex_to_channel": idx_map,
            "sample_stats": fcs_stats,
        },
        "wtml": {
            "root_zid": root_zid,
            "n_nodes": len(nodes),
            "nodes": {z: node_to_jsonable(n) for z, n in nodes.items()},
            "plots": plots_to_dict_list(plots),
        },
    }

    # Write files
    json_path = os.path.join(outdir, f"{sanitize(prefix)}_manifest.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # CSV summary
    csv_rows = nodes_to_csv_rows(nodes, root_zid)
    csv_path = os.path.join(outdir, f"{sanitize(prefix)}_gates.csv")
    # Avoid importing csv earlier? already used in write_csv; ensure it's available
    import csv  # noqa: F401
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        cols = list(csv_rows[0].keys()) if csv_rows else []
        w = csv.DictWriter(f, fieldnames=cols)
        if cols:
            w.writeheader()
            for r in csv_rows:
                w.writerow(r)

    # Plot summary JSON
    plots_path = os.path.join(outdir, f"{sanitize(prefix)}_plots.json")
    with open(plots_path, "w", encoding="utf-8") as f:
        json.dump(plots_to_dict_list(plots), f, indent=2)

    manifest["_outputs"] = {
        "manifest_json": json_path,
        "gates_csv": csv_path,
        "plots_json": plots_path,
    }

    return manifest


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Extract WTML gating + FCS metadata to JSON/CSV (no gating applied).")
    ap.add_argument("--wtml", required=True, help="Path to .WTML")
    ap.add_argument("--fcs", required=True, help="Path to .fcs")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--prefix", default="export", help="Output filename prefix")
    ap.add_argument("--sample-stats", type=int, default=0, help="If >0, compute per-channel stats using up to N events (DATATYPE=F only).")
    ap.add_argument("--max-gates", type=int, default=20000, help="Safety cap for gate traversal.")
    args = ap.parse_args()

    manifest = build_manifest(
        wtml_path=args.wtml,
        fcs_path=args.fcs,
        outdir=args.outdir,
        prefix=args.prefix,
        sample_stats=args.sample_stats,
        max_gates=args.max_gates,
    )

    # Print a short summary to stdout
    out = manifest.get("_outputs", {})
    print("Wrote:")
    for k, v in out.items():
        print(f"  {k}: {v}")

    w = manifest["wtml"]
    f = manifest["fcs"]
    print("")
    print(f"WTML nodes: {w['n_nodes']}, root_zid: {w['root_zid']}")
    print(f"FCS channels: {len(f['params'])}, events: {f['kv'].get('$TOT')}, datatype: {f['kv'].get('$DATATYPE')}")


if __name__ == "__main__":
    main()
