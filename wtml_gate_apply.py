#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
wtml_gate_apply.py

Parse WTML gates and apply them in sequence to FCS events.

This script is designed to work with SpectroFlo WTML templates parsed by
`wtml_fcs_extract.py`, including:
  - Polygon/Rect gates
  - Interval gates
  - Not gates (using _DependingGate)
  - Logical gates (Expression/ExpressionItems)
  - Root/AllEvents pass-through

Notes:
  - WTML gate coordinates are often stored in normalized axis space. By default,
    this script evaluates coordinates in normalized space using each parameter's
    WTML _DataRange (Min/Max). Use `--coord-mode raw` to bypass normalization.
  - Exact proprietary display transforms (e.g., biexponential rendering internals)
    are not reproduced.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from wtml_fcs_extract import (
    WTMLExtractor,
    WTMLGateNode,
    WTMLPlotDesc,
    ensure_dir,
    fcs_channel_names,
    memmap_fcs_data_float32,
    read_fcs_text_segment,
    sanitize,
    safe_int,
)


@dataclass
class TransformConfig:
    # If None, channel/gate max from WTML _DataRange Max is used.
    logicle_t: Optional[float] = None
    # Display decades.
    logicle_m: float = 4.5
    # Approximate width of linear-like region around zero (decades).
    logicle_w: float = 0.5
    # Additional negative decades.
    logicle_a: float = 0.0
    # Optional use of gate XR/YR as additive anchors.
    use_xr_yr_anchor: bool = False
    # Range source for mapping normalized gate coordinates -> raw space.
    # "auto": use FCS channel range when available, otherwise WTML parameter range.
    # "fcs": force FCS channel range.
    # "wtml": force WTML parameter _DataRange.
    range_source: str = "auto"
    # For biex/logicle axes, use gate XR/YR as lower bound of display range.
    use_display_min_for_biex: bool = True
    # Optional fixed lower bound for biex/logicle axes (overrides gate XR/YR when set).
    biex_display_min_override: Optional[float] = None
    # If WTML DataIndex appears inconsistent for a sample, remap by fluorochrome name.
    remap_channels_by_name: bool = True


def build_parent_to_children(nodes: Dict[str, WTMLGateNode]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for zid, node in nodes.items():
        if not node.parent_zid:
            continue
        out.setdefault(node.parent_zid, []).append(zid)
    for p in list(out.keys()):
        out[p] = sorted(out[p], key=lambda z: (nodes[z].name.lower(), z))
    return out


def compute_depths(root_zid: str, parent_to_children: Dict[str, List[str]]) -> Dict[str, int]:
    depths: Dict[str, int] = {root_zid: 0}
    stack = [root_zid]
    while stack:
        z = stack.pop()
        d = depths[z]
        for c in parent_to_children.get(z, []):
            if c in depths:
                continue
            depths[c] = d + 1
            stack.append(c)
    return depths


def compute_paths(root_zid: str, nodes: Dict[str, WTMLGateNode]) -> Dict[str, str]:
    cache: Dict[str, str] = {}

    def _path(zid: str) -> str:
        if zid in cache:
            return cache[zid]
        n = nodes[zid]
        if not n.parent_zid or n.parent_zid not in nodes or zid == root_zid:
            cache[zid] = n.name or zid
            return cache[zid]
        cache[zid] = _path(n.parent_zid) + "/" + (n.name or zid)
        return cache[zid]

    for zid in nodes.keys():
        _path(zid)
    return cache


def _normalize_values(values: np.ndarray, pmin: Optional[float], pmax: Optional[float]) -> np.ndarray:
    if pmin is None or pmax is None or not np.isfinite(pmin) or not np.isfinite(pmax) or pmax == pmin:
        return values
    return (values - pmin) / (pmax - pmin)


def _scale_to_gate_space(
    values: np.ndarray,
    scale: Optional[str],
    pmin: Optional[float],
    pmax: Optional[float],
    transform_anchor: Optional[float],
    tf: TransformConfig,
) -> np.ndarray:
    """
    Map raw axis values into WTML gate coordinate space [~0,1] using axis scale metadata.
    """
    sc = (scale or "Linear").strip().lower()

    if pmin is None or pmax is None or not np.isfinite(pmin) or not np.isfinite(pmax):
        pmin = float(np.nanmin(values))
        pmax = float(np.nanmax(values))
    if pmax == pmin:
        return values * 0.0

    if "linear" in sc:
        return _normalize_values(values, pmin, pmax)

    if "log" in sc and ("biex" not in sc and "logicle" not in sc):
        eps = 1e-12
        lo = pmin if pmin > eps else eps
        hi = pmax if pmax > lo else (lo * 10.0)
        v = np.clip(values, lo, None)
        return _normalize_values(np.log10(v), np.log10(lo), np.log10(hi))

    if "biex" in sc or "logicle" in sc:
        # T/M/W/A-driven biex-like transform:
        #   f(x) = sign(x)*log10(1 + |x|/lin)
        # where lin is derived from T, M and W.
        # This is not exact proprietary SpectroFlo logicle, but it is controllable
        # with familiar parameters and behaves similarly for gating space mapping.
        T = float(tf.logicle_t) if (tf.logicle_t is not None and tf.logicle_t > 0) else float(pmax)
        M = float(tf.logicle_m)
        W = float(tf.logicle_w)
        A = float(tf.logicle_a)

        base_lin = max(1e-12, T / (10.0 ** max(0.1, M)))
        lin = max(1e-12, base_lin * (10.0 ** max(0.0, W)))
        neg_shift = lin * ((10.0 ** max(0.0, A)) - 1.0)

        anchor = 0.0
        if tf.use_xr_yr_anchor and transform_anchor is not None and np.isfinite(transform_anchor):
            anchor = float(transform_anchor)

        x = values - anchor + neg_shift
        lo_x = float(pmin) - anchor + neg_shift
        hi_x = T - anchor + neg_shift

        def symlog(v: np.ndarray, l: float) -> np.ndarray:
            return np.sign(v) * np.log10(1.0 + (np.abs(v) / l))

        lo_t = symlog(np.asarray([lo_x], dtype=np.float64), lin)[0]
        hi_t = symlog(np.asarray([hi_x], dtype=np.float64), lin)[0]
        if hi_t == lo_t:
            hi_t = lo_t + 1.0
        return _normalize_values(symlog(x, lin), lo_t, hi_t)

    return _normalize_values(values, pmin, pmax)


def _axis_scale(node: WTMLGateNode, axis: int) -> str:
    if axis < len(node.axis_scales):
        return node.axis_scales[axis]
    return "Linear"


def _norm_chan(s: Optional[str]) -> str:
    if not s:
        return ""
    return "".join(ch for ch in s.lower() if ch.isalnum())


def attach_plot_display_mins_to_nodes(nodes: Dict[str, WTMLGateNode], plots: List[WTMLPlotDesc]) -> None:
    by_name_x: Dict[str, List[float]] = {}
    by_name_y: Dict[str, List[float]] = {}
    for p in plots:
        nm = (p.plot_gate_name or "").strip()
        if not nm:
            continue
        if p.xrv is not None and np.isfinite(p.xrv):
            by_name_x.setdefault(nm, []).append(float(p.xrv))
        if p.yrv is not None and np.isfinite(p.yrv):
            by_name_y.setdefault(nm, []).append(float(p.yrv))

    def _pick(vals: List[float]) -> Optional[float]:
        if not vals:
            return None
        first = vals[0]
        if all(abs(v - first) <= 1e-9 for v in vals[1:]):
            return first
        # Multiple different PlotDesc ranges for same name: keep gate-local value.
        return None

    for n in nodes.values():
        n.plot_xrv = _pick(by_name_x.get(n.name, []))
        n.plot_yrv = _pick(by_name_y.get(n.name, []))


def resolve_param_data_index(
    node: WTMLGateNode,
    param_idx: int,
    channel_names: Optional[List[str]],
    tf: TransformConfig,
) -> Optional[int]:
    if param_idx < 0 or param_idx >= len(node.params):
        return None
    p = node.params[param_idx]
    di = p.data_index
    if di is None:
        return None
    if not tf.remap_channels_by_name or not channel_names:
        return int(di)

    if 0 <= int(di) < len(channel_names):
        current = _norm_chan(channel_names[int(di)])
    else:
        current = ""

    expected = _norm_chan(p.fluorochrome)
    if not expected:
        return int(di) if 0 <= int(di) < len(channel_names) else None

    # If current channel already matches expected fluorochrome token, keep index.
    if expected and current and expected in current:
        return int(di)

    # Otherwise find candidate channels by fluor token.
    candidates = [i for i, nm in enumerate(channel_names) if expected in _norm_chan(nm)]
    if len(candidates) == 1:
        return int(candidates[0])

    # No unambiguous remap; fallback to original index when valid.
    return int(di) if 0 <= int(di) < len(channel_names) else None


def point_in_polygon_mask(x: np.ndarray, y: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    if vertices.shape[0] < 3:
        return np.zeros(x.shape[0], dtype=bool)
    x0 = vertices[:, 0]
    y0 = vertices[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)

    # Ray casting with small epsilon to avoid division-by-zero on horizontal edges.
    yq = y[:, None]
    xq = x[:, None]
    intersects = ((y0 > yq) != (y1 > yq)) & (xq < (x1 - x0) * (yq - y0) / ((y1 - y0) + 1e-30) + x0)
    return np.count_nonzero(intersects, axis=1) % 2 == 1


def _find_bound_value(bound: Any, key: str) -> Optional[float]:
    if not isinstance(bound, dict):
        return None
    tag = bound.get("_tag")
    if isinstance(tag, str) and tag == key:
        txt = bound.get("_text")
        try:
            return float(txt)
        except Exception:
            return None
    for ch in bound.get("_children", []) or []:
        v = _find_bound_value(ch, key)
        if v is not None:
            return v
    return None


def _evaluate_quad_child_as_unknown(
    node: WTMLGateNode,
    parent_quad: WTMLGateNode,
    data: np.ndarray,
    coord_mode: str,
    tf: TransformConfig,
    fcs_ranges: Optional[List[Optional[float]]],
    channel_names: Optional[List[str]],
) -> Optional[np.ndarray]:
    region = (node.quad_region or "").strip().lower()
    if region not in ("lower_left", "lower_right", "upper_left", "upper_right"):
        return None

    bx = _find_bound_value(parent_quad.geom.bound, "_x")
    by = _find_bound_value(parent_quad.geom.bound, "_y")
    if bx is None or by is None:
        return None

    if len(node.params) < 2:
        return np.zeros(data.shape[0], dtype=bool)
    di_x = resolve_param_data_index(node, 0, channel_names, tf)
    di_y = resolve_param_data_index(node, 1, channel_names, tf)
    if di_x is None or di_y is None:
        return np.zeros(data.shape[0], dtype=bool)

    x = data[:, int(di_x)]
    y = data[:, int(di_y)]
    if coord_mode == "normalized":
        def axis_bounds(param_idx: int, di: int, axis_index: int) -> Tuple[Optional[float], Optional[float]]:
            p = node.params[param_idx]
            sc = _axis_scale(node, axis_index).strip().lower()
            xr_yr = node.plot_xrv if axis_index == 0 else node.plot_yrv
            if xr_yr is None:
                xr_yr = node.xr_value if axis_index == 0 else node.yr_value
            fcs_max = None
            if fcs_ranges is not None and 0 <= di < len(fcs_ranges):
                fcs_max = fcs_ranges[di]
            biex_min = None
            if tf.use_display_min_for_biex and ("biex" in sc or "logicle" in sc):
                if tf.biex_display_min_override is not None and np.isfinite(tf.biex_display_min_override):
                    biex_min = float(tf.biex_display_min_override)
                elif xr_yr is not None and np.isfinite(xr_yr):
                    biex_min = float(xr_yr)

            if tf.range_source == "fcs":
                return (biex_min if biex_min is not None else 0.0), fcs_max
            if tf.range_source == "wtml":
                return p.data_min, p.data_max
            if fcs_max is not None and np.isfinite(fcs_max):
                return (biex_min if biex_min is not None else 0.0), fcs_max
            return p.data_min, p.data_max

        pmin_x, pmax_x = axis_bounds(0, int(di_x), 0)
        pmin_y, pmax_y = axis_bounds(1, int(di_y), 1)
        x = _scale_to_gate_space(
            x,
            scale=_axis_scale(node, 0),
            pmin=pmin_x,
            pmax=pmax_x,
            transform_anchor=(node.plot_xrv if node.plot_xrv is not None else node.xr_value),
            tf=tf,
        )
        y = _scale_to_gate_space(
            y,
            scale=_axis_scale(node, 1),
            pmin=pmin_y,
            pmax=pmax_y,
            transform_anchor=(node.plot_yrv if node.plot_yrv is not None else node.yr_value),
            tf=tf,
        )

    if region == "lower_left":
        return (x <= bx) & (y <= by)
    if region == "lower_right":
        return (x > bx) & (y <= by)
    if region == "upper_left":
        return (x <= bx) & (y > by)
    return (x > bx) & (y > by)


def evaluate_geometry_gate(
    node: WTMLGateNode,
    data: np.ndarray,
    coord_mode: str = "normalized",
    tf: Optional[TransformConfig] = None,
    fcs_ranges: Optional[List[Optional[float]]] = None,
    channel_names: Optional[List[str]] = None,
    parent_quad: Optional[WTMLGateNode] = None,
) -> np.ndarray:
    if tf is None:
        tf = TransformConfig()
    n_events = data.shape[0]
    kind = node.kind

    def axis_bounds(param_idx: int, di: int, axis_index: int) -> Tuple[Optional[float], Optional[float]]:
        p = node.params[param_idx]
        sc = _axis_scale(node, axis_index).strip().lower()
        xr_yr = node.plot_xrv if axis_index == 0 else node.plot_yrv
        if xr_yr is None:
            xr_yr = node.xr_value if axis_index == 0 else node.yr_value
        fcs_max = None
        if fcs_ranges is not None and 0 <= di < len(fcs_ranges):
            fcs_max = fcs_ranges[di]
        biex_min = None
        if tf.use_display_min_for_biex and ("biex" in sc or "logicle" in sc):
            if tf.biex_display_min_override is not None and np.isfinite(tf.biex_display_min_override):
                biex_min = float(tf.biex_display_min_override)
            elif xr_yr is not None and np.isfinite(xr_yr):
                biex_min = float(xr_yr)

        if tf.range_source == "fcs":
            return (biex_min if biex_min is not None else 0.0), fcs_max
        if tf.range_source == "wtml":
            return p.data_min, p.data_max
        # auto
        if fcs_max is not None and np.isfinite(fcs_max):
            return (biex_min if biex_min is not None else 0.0), fcs_max
        return p.data_min, p.data_max

    if kind == "Unknown" and parent_quad is not None and parent_quad.kind == "Quad":
        qmask = _evaluate_quad_child_as_unknown(
            node=node,
            parent_quad=parent_quad,
            data=data,
            coord_mode=coord_mode,
            tf=tf,
            fcs_ranges=fcs_ranges,
            channel_names=channel_names,
        )
        if qmask is not None:
            return qmask

    if kind in ("AllEvents", "Unknown", "Quad"):
        return np.ones(n_events, dtype=bool)

    if kind == "Interval":
        if len(node.params) < 1 or not node.params[0].data_index and node.params[0].data_index != 0:
            return np.zeros(n_events, dtype=bool)
        di0 = resolve_param_data_index(node, 0, channel_names, tf)
        if di0 is None:
            return np.zeros(n_events, dtype=bool)
        di = int(di0)
        vals = data[:, di]
        if coord_mode == "normalized":
            pmin, pmax = axis_bounds(0, di, 0)
            vals = _scale_to_gate_space(
                vals,
                scale=_axis_scale(node, 0),
                pmin=pmin,
                pmax=pmax,
                transform_anchor=node.xr_value,
                tf=tf,
            )

        if node.geom.interval is not None:
            lo, hi = float(node.geom.interval[0]), float(node.geom.interval[1])
            return (vals >= lo) & (vals <= hi)

        if len(node.geom.vertices) >= 2:
            xs = [float(v[0]) for v in node.geom.vertices[:2]]
            lo, hi = min(xs), max(xs)
            return (vals >= lo) & (vals <= hi)
        return np.zeros(n_events, dtype=bool)

    if kind in ("Polygon", "Rect"):
        if len(node.params) < 2:
            return np.zeros(n_events, dtype=bool)
        di_x = resolve_param_data_index(node, 0, channel_names, tf)
        di_y = resolve_param_data_index(node, 1, channel_names, tf)
        if di_x is None or di_y is None:
            return np.zeros(n_events, dtype=bool)

        x = data[:, int(di_x)]
        y = data[:, int(di_y)]
        if coord_mode == "normalized":
            pmin_x, pmax_x = axis_bounds(0, int(di_x), 0)
            pmin_y, pmax_y = axis_bounds(1, int(di_y), 1)
            x = _scale_to_gate_space(
                x,
                scale=_axis_scale(node, 0),
                pmin=pmin_x,
                pmax=pmax_x,
                transform_anchor=(node.plot_xrv if node.plot_xrv is not None else node.xr_value),
                tf=tf,
            )
            y = _scale_to_gate_space(
                y,
                scale=_axis_scale(node, 1),
                pmin=pmin_y,
                pmax=pmax_y,
                transform_anchor=(node.plot_yrv if node.plot_yrv is not None else node.yr_value),
                tf=tf,
            )

        verts = np.asarray(node.geom.vertices, dtype=np.float64)
        if verts.size == 0:
            b = node.geom.bound or {}
            if all(k in b for k in ("_x", "_y", "_width", "_height")):
                x0 = float(b["_x"])
                y0 = float(b["_y"])
                w = float(b["_width"])
                h = float(b["_height"])
                verts = np.asarray(
                    [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]],
                    dtype=np.float64,
                )

        return point_in_polygon_mask(x, y, verts) if verts.size else np.zeros(n_events, dtype=bool)

    return np.ones(n_events, dtype=bool)


def resolve_logical_gate_dependencies(
    node: WTMLGateNode,
    nodes: Dict[str, WTMLGateNode],
    name_to_zids: Dict[str, List[str]],
) -> List[str]:
    deps: List[str] = []
    for it in node.logical_items:
        rz = resolve_logical_gate_reference(node, it, nodes, name_to_zids)
        if rz:
            deps.append(rz)
    return sorted(set(deps))


def _ancestor_name_chain(zid: str, nodes: Dict[str, WTMLGateNode]) -> List[str]:
    out: List[str] = []
    cur = nodes.get(zid)
    while cur is not None:
        out.append(cur.name)
        pz = cur.parent_zid
        if not pz or pz not in nodes:
            break
        cur = nodes.get(pz)
    out.reverse()
    return out


def _is_descendant_of(zid: str, ancestor_zid: str, nodes: Dict[str, WTMLGateNode]) -> bool:
    cur = nodes.get(zid)
    while cur is not None and cur.parent_zid:
        if cur.parent_zid == ancestor_zid:
            return True
        if cur.parent_zid not in nodes:
            return False
        cur = nodes.get(cur.parent_zid)
    return False


def resolve_logical_gate_reference(
    node: WTMLGateNode,
    item: Dict[str, Any],
    nodes: Dict[str, WTMLGateNode],
    name_to_zids: Dict[str, List[str]],
) -> Optional[str]:
    """
    Resolve a logical expression token to a gate z:Id.
    WTML often stores only GateName (+ optional RelativeParentNames), so we
    constrain by local context rather than using global name lookup only.
    """
    gz = item.get("gate_zid")
    if isinstance(gz, str) and gz in nodes:
        return gz

    gn = item.get("gate_name")
    if not isinstance(gn, str) or not gn:
        return None

    candidates = list(name_to_zids.get(gn, []))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Prefer gates under the same logical parent branch.
    if node.parent_zid:
        same_parent = [z for z in candidates if nodes.get(z) and nodes[z].parent_zid == node.parent_zid]
        if len(same_parent) == 1:
            return same_parent[0]
        if same_parent:
            candidates = same_parent

        under_branch = [z for z in candidates if _is_descendant_of(z, node.parent_zid, nodes)]
        if len(under_branch) == 1:
            return under_branch[0]
        if under_branch:
            candidates = under_branch

    # Use RelativeParentNames when present.
    rel = item.get("relative_parent_names")
    if isinstance(rel, list) and rel:
        rel_names = [str(x) for x in rel if str(x)]
        if rel_names:
            rel_match: List[str] = []
            for z in candidates:
                chain = _ancestor_name_chain(z, nodes)
                # Compare against parent chain (exclude candidate self name).
                parent_chain = chain[:-1] if chain else chain
                if len(parent_chain) >= len(rel_names) and parent_chain[-len(rel_names):] == rel_names:
                    rel_match.append(z)
            if len(rel_match) == 1:
                return rel_match[0]
            if rel_match:
                candidates = rel_match

    # Deterministic fallback.
    return sorted(candidates, key=lambda z: (nodes[z].name.lower(), z))[0]


def eval_logical_expression(
    node: WTMLGateNode,
    masks: Dict[str, np.ndarray],
    nodes: Dict[str, WTMLGateNode],
    name_to_zids: Dict[str, List[str]],
    n_events: int,
) -> np.ndarray:
    tokens: List[Tuple[str, Any]] = []
    for it in node.logical_items:
        op = it.get("operator")
        if isinstance(op, str) and op:
            tokens.append(("op", op))
            continue
        rz = resolve_logical_gate_reference(node, it, nodes, name_to_zids)
        if rz and rz in masks:
            tokens.append(("gate", rz))

    if not tokens:
        return np.zeros(n_events, dtype=bool)

    precedence = {"Not": 3, "And": 2, "Or": 1}
    op_map = {"&&": "And", "||": "Or", "!": "Not"}

    output: List[Tuple[str, Any]] = []
    op_stack: List[str] = []
    prev_type: Optional[str] = None

    for t_type, t_val in tokens:
        if t_type == "gate":
            output.append((t_type, t_val))
            prev_type = "gate"
            continue

        op = op_map.get(t_val, t_val)
        if op == "LeftParenthesis":
            op_stack.append(op)
            prev_type = "lparen"
            continue
        if op == "RightParenthesis":
            while op_stack and op_stack[-1] != "LeftParenthesis":
                output.append(("op", op_stack.pop()))
            if op_stack and op_stack[-1] == "LeftParenthesis":
                op_stack.pop()
            prev_type = "rparen"
            continue
        if op not in precedence:
            continue

        unary_not = op == "Not" and prev_type in (None, "op", "lparen")
        while op_stack and op_stack[-1] != "LeftParenthesis":
            top = op_stack[-1]
            if top not in precedence:
                break
            if unary_not:
                if precedence[top] > precedence[op]:
                    output.append(("op", op_stack.pop()))
                else:
                    break
            else:
                if precedence[top] >= precedence[op]:
                    output.append(("op", op_stack.pop()))
                else:
                    break
        op_stack.append(op)
        prev_type = "op"

    while op_stack:
        op = op_stack.pop()
        if op not in ("LeftParenthesis", "RightParenthesis"):
            output.append(("op", op))

    stack: List[np.ndarray] = []
    for t_type, t_val in output:
        if t_type == "gate":
            stack.append(masks.get(t_val, np.zeros(n_events, dtype=bool)))
            continue
        op = t_val
        if op == "Not":
            if not stack:
                stack.append(np.ones(n_events, dtype=bool))
            a = stack.pop()
            stack.append(~a)
        elif op in ("And", "Or"):
            if len(stack) < 2:
                stack.append(np.zeros(n_events, dtype=bool))
                continue
            b = stack.pop()
            a = stack.pop()
            stack.append(a & b if op == "And" else (a | b))

    if not stack:
        return np.zeros(n_events, dtype=bool)
    return stack[-1]


def build_eval_order(root_zid: str, nodes: Dict[str, WTMLGateNode], name_to_zids: Dict[str, List[str]]) -> List[str]:
    deps: Dict[str, Set[str]] = {}
    for zid, node in nodes.items():
        d: Set[str] = set()
        if node.parent_zid and node.parent_zid in nodes:
            d.add(node.parent_zid)
        if node.kind == "Not" and node.depending_gate_zid and node.depending_gate_zid in nodes:
            d.add(node.depending_gate_zid)
        if node.kind == "Logical":
            for dz in resolve_logical_gate_dependencies(node, nodes, name_to_zids):
                d.add(dz)
        d.discard(zid)
        deps[zid] = d

    indeg = {z: len(deps[z]) for z in nodes.keys()}
    rev: Dict[str, Set[str]] = {z: set() for z in nodes.keys()}
    for z, ds in deps.items():
        for d in ds:
            rev[d].add(z)

    ready = sorted([z for z, k in indeg.items() if k == 0], key=lambda z: (z != root_zid, nodes[z].name.lower(), z))
    out: List[str] = []
    while ready:
        z = ready.pop(0)
        out.append(z)
        for nxt in sorted(rev[z], key=lambda k: (nodes[k].name.lower(), k)):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=lambda k: (k != root_zid, nodes[k].name.lower(), k))

    if len(out) != len(nodes):
        missing = [z for z in nodes.keys() if z not in set(out)]
        out.extend(sorted(missing, key=lambda k: (k != root_zid, nodes[k].name.lower(), k)))
    return out


@dataclass
class GateResult:
    zid: str
    name: str
    kind: str
    parent_zid: Optional[str]
    depth: int
    path: str
    order: int
    n_events: int
    pct_of_parent: float
    pct_of_total: float
    data_indices: List[int]
    fcs_channels: List[str]
    axis_scales: List[str]
    vertices: List[Tuple[float, float]]
    interval: Optional[Tuple[float, float]]
    depending_gate_zid: Optional[str]
    logical_items: List[Dict[str, Any]]


def apply_gates(
    wtml_path: str,
    fcs_path: str,
    max_events: int = 0,
    coord_mode: str = "normalized",
    max_gates: int = 20000,
    tf: Optional[TransformConfig] = None,
) -> Dict[str, Any]:
    if tf is None:
        tf = TransformConfig()
    fcs_info = read_fcs_text_segment(fcs_path)
    kv = fcs_info["kv"]
    par = safe_int(kv.get("$PAR"), 0)
    tot = safe_int(kv.get("$TOT"), 0)
    if par <= 0 or tot <= 0:
        raise RuntimeError(f"Invalid FCS dimensions: PAR={par}, TOT={tot}")

    mm = memmap_fcs_data_float32(fcs_path, fcs_info)
    if max_events and max_events > 0:
        n = min(int(max_events), mm.shape[0])
        data = np.asarray(mm[:n, :], dtype=np.float64)
    else:
        data = np.asarray(mm, dtype=np.float64)
    n_events = data.shape[0]

    wx = WTMLExtractor(wtml_path)
    wx.parse()
    root_zid, nodes = wx.extract_gate_graph(max_gates=max_gates)
    plots = wx.extract_plots()
    attach_plot_display_mins_to_nodes(nodes, plots)

    idx_to_name = fcs_channel_names(kv)
    fcs_ranges: List[Optional[float]] = []
    for i in range(1, par + 1):
        try:
            fcs_ranges.append(float(int(str(kv.get(f"$P{i}R", "0")).strip())))
        except Exception:
            fcs_ranges.append(None)
    for n in nodes.values():
        chans: List[str] = []
        for di in n.data_indices:
            if 0 <= di < len(idx_to_name):
                chans.append(idx_to_name[di])
            else:
                chans.append(f"UNKNOWN_DI_{di}")
        n.fcs_channels = chans

    parent_to_children = build_parent_to_children(nodes)
    depths = compute_depths(root_zid, parent_to_children)
    paths = compute_paths(root_zid, nodes)
    name_to_zids: Dict[str, List[str]] = {}
    for z, n in nodes.items():
        name_to_zids.setdefault(n.name, []).append(z)

    order = build_eval_order(root_zid, nodes, name_to_zids)

    masks: Dict[str, np.ndarray] = {}
    results: List[GateResult] = []
    all_true = np.ones(n_events, dtype=bool)

    for i, zid in enumerate(order):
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
                coord_mode=coord_mode,
                tf=tf,
                fcs_ranges=fcs_ranges,
                channel_names=idx_to_name,
                parent_quad=nodes.get(node.parent_zid) if node.parent_zid else None,
            )
            gate_mask = parent_mask & g

        masks[zid] = gate_mask
        n_gate = int(np.count_nonzero(gate_mask))
        n_parent = int(np.count_nonzero(parent_mask))
        pct_parent = (100.0 * n_gate / n_parent) if n_parent > 0 else 0.0
        pct_total = (100.0 * n_gate / n_events) if n_events > 0 else 0.0

        results.append(
            GateResult(
                zid=zid,
                name=node.name,
                kind=node.kind,
                parent_zid=node.parent_zid,
                depth=depths.get(zid, -1),
                path=paths.get(zid, node.name or zid),
                order=i,
                n_events=n_gate,
                pct_of_parent=pct_parent,
                pct_of_total=pct_total,
                data_indices=list(node.data_indices),
                fcs_channels=list(node.fcs_channels),
                axis_scales=list(node.axis_scales),
                vertices=list(node.geom.vertices),
                interval=tuple(node.geom.interval) if node.geom.interval else None,
                depending_gate_zid=node.depending_gate_zid,
                logical_items=list(node.logical_items),
            )
        )

    return {
        "inputs": {"wtml_path": os.path.abspath(wtml_path), "fcs_path": os.path.abspath(fcs_path)},
        "config": {
            "coord_mode": coord_mode,
            "max_events": int(max_events),
            "logicle_t": tf.logicle_t,
            "logicle_m": tf.logicle_m,
            "logicle_w": tf.logicle_w,
            "logicle_a": tf.logicle_a,
            "use_xr_yr_anchor": tf.use_xr_yr_anchor,
            "range_source": tf.range_source,
            "use_display_min_for_biex": tf.use_display_min_for_biex,
            "biex_display_min_override": tf.biex_display_min_override,
            "remap_channels_by_name": tf.remap_channels_by_name,
        },
        "fcs": {
            "tot_events_in_file": int(tot),
            "events_used": int(n_events),
            "par": int(par),
            "datatype": kv.get("$DATATYPE"),
        },
        "wtml": {
            "root_zid": root_zid,
            "n_nodes": len(nodes),
            "eval_order_zids": order,
        },
        "gates": [
            {
                "zid": r.zid,
                "name": r.name,
                "kind": r.kind,
                "parent_zid": r.parent_zid,
                "depth": r.depth,
                "path": r.path,
                "order": r.order,
                "n_events": r.n_events,
                "pct_of_parent": r.pct_of_parent,
                "pct_of_total": r.pct_of_total,
                "data_indices": r.data_indices,
                "fcs_channels": r.fcs_channels,
                "axis_scales": r.axis_scales,
                "vertices": [[float(x), float(y)] for (x, y) in r.vertices],
                "interval": [float(r.interval[0]), float(r.interval[1])] if r.interval else None,
                "depending_gate_zid": r.depending_gate_zid,
                "logical_items": r.logical_items,
            }
            for r in results
        ],
    }


def write_outputs(outdir: str, prefix: str, result: Dict[str, Any]) -> Dict[str, str]:
    ensure_dir(outdir)
    pfx = sanitize(prefix)
    json_path = os.path.join(outdir, f"{pfx}_gate_apply.json")
    csv_path = os.path.join(outdir, f"{pfx}_gate_apply.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    rows = []
    for g in result["gates"]:
        rows.append(
            {
                "order": g["order"],
                "zid": g["zid"],
                "name": g["name"],
                "path": g["path"],
                "kind": g["kind"],
                "parent_zid": g["parent_zid"] or "",
                "depth": g["depth"],
                "n_events": g["n_events"],
                "pct_of_parent": f"{g['pct_of_parent']:.6f}",
                "pct_of_total": f"{g['pct_of_total']:.6f}",
                "data_indices": ",".join(str(x) for x in g["data_indices"]),
                "fcs_channels": ",".join(g["fcs_channels"]),
                "axis_scales": ",".join(g.get("axis_scales") or []),
                "n_vertices": len(g["vertices"]),
                "interval": "" if g["interval"] is None else f"{g['interval'][0]},{g['interval'][1]}",
                "depending_gate_zid": g["depending_gate_zid"] or "",
            }
        )

    cols = list(rows[0].keys()) if rows else [
        "order",
        "zid",
        "name",
        "path",
        "kind",
        "parent_zid",
        "depth",
        "n_events",
        "pct_of_parent",
        "pct_of_total",
        "data_indices",
        "fcs_channels",
        "axis_scales",
        "n_vertices",
        "interval",
        "depending_gate_zid",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    return {"json": json_path, "csv": csv_path}


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply WTML gates sequentially to FCS events.")
    ap.add_argument("--wtml", required=True, help="Path to .WTML")
    ap.add_argument("--fcs", required=True, help="Path to .fcs")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--prefix", default="export", help="Output filename prefix")
    ap.add_argument(
        "--coord-mode",
        choices=["normalized", "raw"],
        default="normalized",
        help="Interpret WTML gate coordinates in normalized or raw data space.",
    )
    ap.add_argument("--max-events", type=int, default=0, help="If >0, evaluate only first N events.")
    ap.add_argument("--max-gates", type=int, default=20000, help="Safety cap for gate traversal.")
    ap.add_argument("--logicle-t", type=float, default=0.0, help="Override T (top of scale) for biex/logicle axes. 0 means use WTML DataRange Max.")
    ap.add_argument("--logicle-m", type=float, default=4.5, help="M parameter (display decades) for biex/logicle mapping.")
    ap.add_argument("--logicle-w", type=float, default=0.5, help="W parameter (linear-like width) for biex/logicle mapping.")
    ap.add_argument("--logicle-a", type=float, default=0.0, help="A parameter (additional negative decades) for biex/logicle mapping.")
    ap.add_argument(
        "--use-xr-yr-anchor",
        action="store_true",
        help="Apply gate XR/YR as additive anchors in biex/logicle mapping (off by default).",
    )
    ap.add_argument(
        "--range-source",
        choices=["auto", "fcs", "wtml"],
        default="auto",
        help="Channel range source for normalized gate mapping.",
    )
    ap.add_argument(
        "--no-display-min-for-biex",
        action="store_true",
        help="Do not use gate XR/YR as lower range bound on biex/logicle axes.",
    )
    ap.add_argument(
        "--biex-display-min-override",
        type=float,
        default=None,
        help="Optional fixed lower bound for biex/logicle axes (e.g. -1000).",
    )
    ap.add_argument(
        "--no-remap-channels-by-name",
        action="store_true",
        help="Disable fluorochrome name-based channel remapping fallback.",
    )
    ap.add_argument(
        "--target",
        action="append",
        default=[],
        help="Optional target gate count in form 'Gate Name=12345'. Can be repeated.",
    )
    args = ap.parse_args()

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

    result = apply_gates(
        wtml_path=args.wtml,
        fcs_path=args.fcs,
        max_events=args.max_events,
        coord_mode=args.coord_mode,
        max_gates=args.max_gates,
        tf=tf,
    )
    outputs = write_outputs(args.outdir, args.prefix, result)

    print("Wrote:")
    for k, v in outputs.items():
        print(f"  {k}: {v}")
    print("")
    print(f"WTML gates: {result['wtml']['n_nodes']}, root_zid: {result['wtml']['root_zid']}")
    print(
        "FCS events used: "
        f"{result['fcs']['events_used']} / {result['fcs']['tot_events_in_file']}, "
        f"coord_mode={result['config']['coord_mode']}"
    )

    if args.target:
        by_name = {g["name"]: g for g in result["gates"]}
        parsed: List[Tuple[str, int]] = []
        for raw in args.target:
            if "=" not in raw:
                continue
            n, c = raw.rsplit("=", 1)
            n = n.strip()
            try:
                cnt = int(c.strip())
            except Exception:
                continue
            if n:
                parsed.append((n, cnt))
        if parsed:
            print("")
            print("Target comparison:")
            for name, tgt in parsed:
                g = by_name.get(name)
                if g is None:
                    print(f"  {name}: missing")
                    continue
                obs = int(g["n_events"])
                err = obs - tgt
                pct = (100.0 * err / tgt) if tgt else 0.0
                print(f"  {name}: observed={obs}, target={tgt}, diff={err} ({pct:.2f}%)")


if __name__ == "__main__":
    main()
