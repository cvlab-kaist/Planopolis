"""
E2 (uwm docs/experiments/E2_shape_slat_dino_cond.md): the layout maps as images for an image encoder.

The maps are read from the store's source dataset through its adapter (the store's dataset.json names
the adapter, its source and its options), so the maps are exactly the ones the store was built from.

Pipeline per map: standard-form map (row 0 = +y edge, heights above the box floor, see layout_ss_utils)
-> box_maps (what this box sees, below) -> D4 element k (the same k as the SLAT target, through map_to_xy /
d4_transform_2d_np / xy_to_map) -> nearest resize to image_size -> renderer -> float32 [3, S, S] in [0, 1].

box_maps: a surface below the box floor (h < 0) is nothing in this box -> empty (label 0, height NaN).
A surface above the box top (h >= extent_m) is handled by `above_box`:
    none    (default) no information: label -1 and height +inf, drawn in the no-data colours below
    label   the label, height clipped to the box top
    unknown the unknown label (spec.unknown_label), height clipped to the box top

With image_size 512, one 16 px encoder patch covers 1/32 of the chunk (1.5625 m for 50 m chunks, 1.25 m
for 40 m), i.e. exactly one 32^3 SLAT token column: image patch (row r, col c) lies over token column
x = c, y = G - 1 - r.

Renderers (by name, in config):
    palette  semantic: the store's label colours (empty = class 0's colour, unknown = spec.unknown_color),
             no information (-1) -> black
    gray     height:   R = G = B = h / extent_m (float, no 8-bit quantisation), no surface (NaN) -> red,
             no information (+inf) -> blue
    turbo    height:   turbo colour map of h / extent_m, no surface (NaN) -> white, no information (+inf) -> black
"""

import os
import sys
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .layout_ss_utils import LayoutSpec, d4_transform_2d_np, map_to_xy, xy_to_map

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

MAP_KINDS = ("semantic", "height")
ABOVE_BOX = ("none", "label", "unknown")
NODATA_GRAY = (1.0, 0.0, 0.0)  # no surface
NODATA_TURBO = (1.0, 1.0, 1.0)
NOINFO_PALETTE = (0.0, 0.0, 0.0)  # no information (above_box none)
NOINFO_GRAY = (0.0, 0.0, 1.0)
NOINFO_TURBO = (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------------------------
# Source maps (through the store's adapter)
# ---------------------------------------------------------------------------------------------


def adapter_from_manifest(manifest: dict):
    """The adapter a store was built with (dataset.json "adapter": name, source, options)."""
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from data_toolkit_city.adapters import get_adapter

    a = manifest["adapter"]
    return get_adapter(a["name"], a.get("source"), **(a.get("options") or {}))


def load_maps(adapter, split: str, chunk: str) -> Tuple[np.ndarray, np.ndarray]:
    """(semantic int32 [-1 = unknown], height float32 [NaN = unknown]) in the standard map form."""
    rec = adapter.load(split, chunk)
    return np.asarray(rec.semantic, dtype=np.int32), np.asarray(rec.height, dtype=np.float32)


def box_maps(sem: np.ndarray, h: np.ndarray, spec: LayoutSpec, above_box: str = "none") -> Tuple[np.ndarray, np.ndarray]:
    """The maps as this box sees them (module docstring): below-box surfaces -> empty, above-box -> above_box."""
    if above_box not in ABOVE_BOX:
        raise ValueError(f"unknown above_box '{above_box}' ({' | '.join(ABOVE_BOX)})")
    sem = np.array(sem, dtype=np.int32, copy=True)
    h = np.array(h, dtype=np.float32, copy=True)
    h[sem < 0] = np.inf  # no map data (e.g. outside a scene canvas): no information
    hv = np.nan_to_num(h, nan=-1.0, posinf=-1.0)
    below = np.isfinite(h) & (hv < 0)
    sem[below], h[below] = spec.empty_label, np.nan
    above = np.isfinite(h) & (hv >= spec.extent_m)  # (hv of no-data pixels is -1, they stay -1 / +inf)
    if above_box == "none":
        sem[above], h[above] = -1, np.inf
    else:
        h[above] = spec.extent_m
        if above_box == "unknown":
            sem[above] = spec.unknown_label
    return sem, h


def d4_map(m: np.ndarray, k: int) -> np.ndarray:
    """D4 element k (layout_ss_utils.d4_transform) applied to a map-ordered [rows, cols] array."""
    if k == 0:
        return m
    return xy_to_map(d4_transform_2d_np(map_to_xy(m), k))


def resize_nearest(m: np.ndarray, size: int) -> np.ndarray:
    """Nearest resize of a square [S, S] map to [size, size] (pixel centres; labels and NaN stay intact)."""
    src = m.shape[0]
    if src == size:
        return m
    idx = np.minimum(((np.arange(size) + 0.5) * src / size).astype(np.int64), src - 1)
    return m[idx][:, idx]


# ---------------------------------------------------------------------------------------------
# Renderers: map [S, S] -> float32 [3, S, S] in [0, 1]
# ---------------------------------------------------------------------------------------------


def render_palette(sem: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    lut = np.concatenate([spec.palette.astype(np.float32) / 255.0, np.float32([NOINFO_PALETTE])], 0)
    idx = np.where((sem >= 0) & (sem < spec.n_layout), sem, spec.n_layout)
    return np.ascontiguousarray(lut[idx].transpose(2, 0, 1))


def render_gray(h: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    v = np.clip(np.nan_to_num(h / spec.extent_m, nan=0.0, posinf=0.0), 0.0, 1.0).astype(np.float32)
    img = np.repeat(v[None], 3, 0)
    for mask, col in ((np.isnan(h), NODATA_GRAY), (np.isposinf(h), NOINFO_GRAY)):
        for c, val in enumerate(col):
            img[c][mask] = val
    return img


def _turbo(x: np.ndarray) -> np.ndarray:
    """Polynomial approximation of the turbo colour map (A. Mikhailov, Google, 2019), x in [0, 1]."""
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return np.clip(np.stack([r, g, b]), 0.0, 1.0).astype(np.float32)


def render_turbo(h: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    img = _turbo(np.clip(np.nan_to_num(h / spec.extent_m, nan=0.0, posinf=0.0), 0.0, 1.0))
    for mask, col in ((np.isnan(h), NODATA_TURBO), (np.isposinf(h), NOINFO_TURBO)):
        for c, val in enumerate(col):
            img[c][mask] = val
    return img


RENDERERS: Dict[str, Tuple[str, Callable[[np.ndarray, LayoutSpec], np.ndarray]]] = {
    "palette": ("semantic", render_palette),
    "gray": ("height", render_gray),
    "turbo": ("height", render_turbo),
}


def render_source(
    maps: Dict[str, np.ndarray], render: str, spec: LayoutSpec, k: int, image_size: int, above_box: str = "none"
) -> np.ndarray:
    """One condition image: box_maps (above_box), the renderer's map kind, D4 k, nearest resize, render -> [3, size, size]."""
    if render not in RENDERERS:
        raise KeyError(f"unknown renderer '{render}', available: {sorted(RENDERERS)}")
    kind, fn = RENDERERS[render]
    sem, h = box_maps(maps["semantic"], maps["height"], spec, above_box)  # idempotent
    return fn(resize_nearest(d4_map({"semantic": sem, "height": h}[kind], k), image_size), spec)


def image_to_uint8(img: np.ndarray) -> np.ndarray:
    """[3, H, W] in [0, 1] -> [H, W, 3] uint8 (for logging)."""
    return (np.clip(img.transpose(1, 2, 0), 0, 1) * 255 + 0.5).astype(np.uint8)
