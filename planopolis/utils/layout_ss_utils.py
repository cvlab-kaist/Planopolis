"""
E1-2 (docs/experiments/E1-2_extrusion_lift.md): layout lift for the SS stage.

This module is dataset-agnostic. Everything that depends on the dataset (chunk size, map resolution,
label set) comes from a LayoutSpec, which is stored in the precomputed store's dataset.json and read
back by the dataset, the trainer and the evaluation (see data_toolkit_city/adapters for the
dataset-specific side).

Conventions
-----------
- A chunk is a cube of edge spec.extent_m metres, local [0, extent_m]^3, mapped to TRELLIS's unit cube
  [-0.5, 0.5]^3 (local / extent_m - 0.5).
- Volumes are indexed [x, y, z] (z = up), the order TRELLIS uses for the SS occupancy grid and its
  latent ([C, X, Y, Z]).
- Maps are spec.map_res x spec.map_res px, row 0 = the +y edge and column 0 = x = 0, so
  map[row, col] -> x = col, y = map_res - 1 - row. Semantic ids are the unified labels 0 .. n_labels - 1
  with 0 = empty (no surface); heights are metres above the box floor, NaN exactly where the label is empty.
  A height < 0 is a surface below the box, a height >= extent_m one above the box top.
- SS occupancy is ss_res^3 (64^3); the SS latent is latent_res^3 (16^3).

Layout labels (store format layout_ss/v2): the n_labels map classes (0 = empty) + unknown (= n_labels).
Every voxel of the box has exactly one layout label, set per map pixel (semantic -1 = no map data, e.g.
outside a scene canvas: the whole z column is unknown):
    surface inside the box (0 <= h < extent_m): the voxel containing h gets the pixel's class, the voxels
        below it are unknown (not observed from above), the voxels above it are empty;
    surface above the box top (h >= extent_m): the whole z column is unknown;
    surface below the box (h < 0) or no surface (NaN): the whole z column is empty.

Top outline (spec.top_outline_vox = W > 0, 2026-10-20): the pixels whose surface is above the box top form, per
class, the region of what passes through the box top. Its pixels within W voxels (W x px_per_col px, Chebyshev) of
the region's edge get the pixel's class at the top voxel of the box, unknown below; the rest of the region stays
unknown over the full height. Lower boxes of a tall building so get the outline of its footprint (its walls, as
far as the maps show them) at their top. No-data pixels and pixels beyond the map edge count as inside every
region, so box and canvas edges make no outline. The rule uses the maps only, the same in the store and in
generation. W = 0 is the plain rule above.
"""

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

STORE_FORMAT = "layout_ss/v2"
STORE_MANIFEST = "dataset.json"
UNKNOWN_NAME = "unknown"
UNKNOWN_COLOR = (255, 0, 255)


# ---------------------------------------------------------------------------------------------
# Spec and store manifest
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LayoutSpec:
    """Geometry and label set of one precomputed store."""

    extent_m: float  # chunk edge length (m)
    map_res: int  # input map size (px)
    label_names: Tuple[str, ...]  # map classes, index = semantic id, 0 = empty
    label_colors: Tuple[Tuple[int, int, int], ...]  # RGB per map class
    unknown_name: str = UNKNOWN_NAME
    unknown_color: Tuple[int, int, int] = UNKNOWN_COLOR
    ss_res: int = 64
    latent_res: int = 16
    top_outline_vox: int = 0  # outline width (voxels) of above-box regions at the box top, 0 = off (module docstring)

    def __post_init__(self):
        object.__setattr__(self, "label_names", tuple(self.label_names))
        object.__setattr__(self, "label_colors", tuple(tuple(int(v) for v in c) for c in self.label_colors))
        object.__setattr__(self, "unknown_color", tuple(int(v) for v in self.unknown_color))
        assert len(self.label_names) == len(self.label_colors), "one colour per label"
        assert len(self.label_names) >= 2 and self.n_layout <= 255, "labels must fit in uint8 with the unknown label"
        assert self.map_res % self.ss_res == 0, f"map_res {self.map_res} must be a multiple of ss_res {self.ss_res}"
        assert self.ss_res % self.latent_res == 0
        assert 0 <= self.top_outline_vox <= self.ss_res

    @property
    def n_labels(self) -> int:
        """Map classes, including empty (0)."""
        return len(self.label_names)

    @property
    def empty_label(self) -> int:
        """No surface / known air."""
        return 0

    @property
    def unknown_label(self) -> int:
        """Below the observed surface (layout volume only, never a map class)."""
        return self.n_labels

    @property
    def n_layout(self) -> int:
        """Labels of the layout volume: map classes + unknown."""
        return self.n_labels + 1

    @property
    def layout_names(self) -> Tuple[str, ...]:
        return self.label_names + (self.unknown_name,)

    @property
    def palette(self) -> np.ndarray:
        return np.array(self.label_colors + (self.unknown_color,), dtype=np.uint8)

    @property
    def voxel_m(self) -> float:
        return self.extent_m / self.ss_res

    @property
    def cell_m(self) -> float:
        """Edge of one latent cell (m)."""
        return self.extent_m / self.latent_res

    @property
    def px_per_col(self) -> int:
        return self.map_res // self.ss_res

    @property
    def pool(self) -> int:
        return self.ss_res // self.latent_res

    @property
    def cell_count(self) -> int:
        """Layout count of one latent cell: (map px per cell)^2 x voxels per cell in z."""
        return (self.map_res // self.latent_res) ** 2 * self.pool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label_names"] = list(self.label_names)
        d["label_colors"] = [list(c) for c in self.label_colors]
        d["unknown_color"] = list(self.unknown_color)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LayoutSpec":
        return cls(**d)


def find_store_manifest(path: str) -> str:
    """dataset.json of a store, given the store root or one of its split directories."""
    for cand in (os.path.join(path, STORE_MANIFEST), os.path.join(os.path.dirname(os.path.normpath(path)), STORE_MANIFEST)):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"no {STORE_MANIFEST} in {path} or its parent; precompute the store first")


def load_store_manifest(path: str) -> dict:
    manifest = json.load(open(find_store_manifest(path)))
    assert manifest.get("format") == STORE_FORMAT, f"unsupported store format {manifest.get('format')}"
    return manifest


def spec_from_manifest(manifest: dict) -> LayoutSpec:
    return LayoutSpec.from_dict(manifest["spec"])


def check_same_spec(a: LayoutSpec, b: LayoutSpec, what: str = "") -> None:
    if a != b:
        diff = {k: (v, b.to_dict()[k]) for k, v in a.to_dict().items() if v != b.to_dict()[k]}
        raise ValueError(f"layout spec mismatch{' (' + what + ')' if what else ''}: {diff}")


# ---------------------------------------------------------------------------------------------
# Layout: per-pixel surface / unknown / empty -> pooled [n_layout, r, r, r] counts
# ---------------------------------------------------------------------------------------------


def map_to_xy(arr: np.ndarray) -> np.ndarray:
    """[rows, cols, ...] map-ordered array (row 0 = +y edge) -> [x, y, ...] volume order."""
    return np.ascontiguousarray(np.swapaxes(arr, 0, 1)[:, ::-1])


def xy_to_map(arr: np.ndarray) -> np.ndarray:
    """Inverse of map_to_xy: [x, y, ...] -> [rows, cols, ...] (row 0 = +y edge)."""
    return np.ascontiguousarray(np.swapaxes(arr[:, ::-1], 0, 1))


def _check_maps(semantic: np.ndarray, height: np.ndarray, spec: LayoutSpec):
    """-> (semantic int64 with no-data pixels set to empty, height float32, no-data mask)."""
    assert semantic.shape == (spec.map_res, spec.map_res) and height.shape == (spec.map_res, spec.map_res)
    semantic = semantic.astype(np.int64)
    assert semantic.min() >= -1 and semantic.max() < spec.n_labels, f"semantic ids out of range [{semantic.min()}, {semantic.max()}]"
    nodata = semantic < 0
    return np.where(nodata, spec.empty_label, semantic), np.where(nodata, np.nan, height).astype(np.float32), nodata


def surface_voxel(height: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    """
    Per pixel: index of the ss_res^3 voxel containing the surface (int64, same shape as height):
    -1 for no surface (NaN) or a surface below the box, ss_res for a surface at or above the box top.
    """
    k = np.floor(np.nan_to_num(height, nan=-1.0) / spec.voxel_m)
    k = np.clip(k, -1, spec.ss_res).astype(np.int64)
    k[~np.isfinite(height)] = -1
    return k


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary erosion of a 2D mask by a (2r + 1)^2 square; outside the array counts as inside."""
    m = np.pad(mask, r, mode="constant", constant_values=True)
    m = np.lib.stride_tricks.sliding_window_view(m, 2 * r + 1, axis=0).all(-1)
    return np.lib.stride_tricks.sliding_window_view(m, 2 * r + 1, axis=1).all(-1)


def top_outline(semantic: np.ndarray, height: np.ndarray, nodata: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    """
    Per pixel (map order, bool): on the outline of an above-box region at the box top (module docstring);
    all False with the outline off. semantic / height / nodata as returned by _check_maps.
    """
    out = np.zeros(height.shape, dtype=bool)
    if spec.top_outline_vox == 0:
        return out
    r = spec.top_outline_vox * spec.px_per_col
    above = (np.nan_to_num(height, nan=-1.0) >= spec.extent_m) & ~nodata
    for c in np.unique(semantic[above]):
        region = above & (semantic == c)
        out |= region & ~_erode(region | nodata, r)
    return out


def observed_surface(semantic: np.ndarray, height: np.ndarray, nodata: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    """
    Per pixel (map order): the voxel of the surface the layout uses, as surface_voxel, with no-data pixels at
    ss_res (unknown over the full height) and the top outline at the top voxel (ss_res - 1).
    """
    k = surface_voxel(height, spec)
    k[nodata] = spec.ss_res
    k[top_outline(semantic, height, nodata, spec)] = spec.ss_res - 1
    return k


def column_layout(semantic: np.ndarray, height: np.ndarray, spec: LayoutSpec):
    """
    Column summary at ss_res^2 (for metrics and visualisation; the model input is the per-pixel
    layout_counts). A px_per_col x px_per_col block is empty only if none of its pixels has a surface in
    or above the box (pixels with no surface or a surface below the box are empty); otherwise it gets the
    majority label and the max height of those pixels. With the top outline, an above-box column with an outline
    pixel gets the height of the top voxel's centre instead: the surface the layout shows there.

    Returns:
        col_cls: [R, R] uint8 in [x, y] order, unified labels (0 = empty).
        col_h:   [R, R] float32 in [x, y] order, metres above the box floor (>= extent_m: surface above the
                 box top, the column is unknown), NaN where col_cls == empty.
    """
    R, P = spec.ss_res, spec.px_per_col
    semantic, height, nodata = _check_maps(semantic, height, spec)
    outline = top_outline(semantic, height, nodata, spec).reshape(R, P, R, P).any((1, 3))
    present = np.isfinite(height) & (np.nan_to_num(height, nan=-1.0) >= 0)  # a surface in or above the box
    labels = np.where(present, semantic, spec.empty_label)

    blocks = labels.reshape(R, P, R, P).transpose(0, 2, 1, 3).reshape(R, R, -1)
    counts = np.stack([(blocks == c).sum(-1) for c in range(spec.n_labels)], axis=-1)  # [R, R, n_labels]
    counts[..., spec.empty_label] = 0
    col_cls = counts.argmax(-1).astype(np.uint8)  # ties -> lowest label
    col_cls[counts.sum(-1) == 0] = spec.empty_label

    h_blocks = np.where(present, height, -np.inf).reshape(R, P, R, P)
    col_h = h_blocks.max(axis=(1, 3)).astype(np.float32)
    col_h[col_cls == spec.empty_label] = np.nan

    col_h[outline & (col_h >= spec.extent_m)] = spec.extent_m - 0.5 * spec.voxel_m
    return map_to_xy(col_cls), map_to_xy(col_h)


def layout_cell_count(spec: LayoutSpec, res: Optional[int] = None) -> int:
    """Layout count of one cell of a res^3 layout grid: (map px per cell)^2 x ss_res voxels per cell in z
    (res = latent_res: spec.cell_count = 4096; res = ss_res = 64: 8 x 8 px x 1 voxel = 64)."""
    res = spec.latent_res if res is None else res
    assert spec.ss_res % res == 0 and spec.map_res % res == 0, f"layout res {res} must divide ss_res and map_res"
    return (spec.map_res // res) ** 2 * (spec.ss_res // res)


def layout_counts(semantic: np.ndarray, height: np.ndarray, spec: LayoutSpec, res: Optional[int] = None) -> np.ndarray:
    """
    The layout volume, pooled to a res^3 grid (default the latent grid): [n_layout, r, r, r] counts in [x, y, z] order,
    uint16 (uint8 for res = ss_res: at most 64 per cell).
    Each map pixel contributes one ss_res-voxel z column (surface voxel = its class, below = unknown,
    above = empty; see the module docstring); a cell counts (map px per cell)^2 x pool voxels
    (layout_cell_count; spec.cell_count on the latent grid), so the counts of a cell sum to it.
    res = ss_res is the unpooled 64^3 layout (8 x 8 px x 1 z per voxel): sum-pooling it over pool^3 blocks gives the
    latent-grid counts exactly (S1v2 Arm 2, docs/experiments/S1v2_layout_enc_cmp_and_poc_plan.md).
    """
    r = spec.latent_res if res is None else res
    p = spec.ss_res // r
    cell = layout_cell_count(spec, r)
    q = spec.map_res // r  # map px per cell side
    semantic, height, nodata = _check_maps(semantic, height, spec)
    k = map_to_xy(observed_surface(semantic, height, nodata, spec))  # [X, Y] px
    sem = map_to_xy(semantic)
    bx = np.arange(spec.map_res) // q
    cell_xy = (bx[:, None] * r + bx[None, :])  # [X, Y] -> latent column index

    out = np.zeros((spec.n_layout, r * r, r), dtype=np.int64)
    inside = (k >= 0) & (k < spec.ss_res)
    jz = k[inside] // p
    np.add.at(out, (sem[inside], cell_xy[inside], jz), 1)  # surface voxels
    for j in range(r):  # unknown voxels below the surface: clip(k - p * j, 0, p) per pixel and cell layer
        n_unk = np.clip(k - p * j, 0, p)
        out[spec.unknown_label, :, j] = np.bincount(cell_xy.ravel(), weights=n_unk.ravel(), minlength=r * r)
    out[spec.empty_label] += cell - out.sum(0)  # the rest is empty
    assert out.min() >= 0
    return out.reshape(spec.n_layout, r, r, r).astype(np.uint8 if cell <= 255 else np.uint16)


def pool_layout_counts(counts, factor: int):
    """Sum-pool [..., C, R, R, R] layout counts by factor^3 (64^3 -> 16^3 with factor 4); numpy or torch, int64 out."""
    if isinstance(counts, torch.Tensor):
        c = counts.long()
    else:
        c = torch.from_numpy(np.asarray(counts).astype(np.int64))
    *lead, C, R, _, _ = c.shape
    s = R // factor
    out = c.reshape(*lead, C, s, factor, s, factor, s, factor).sum((-5, -3, -1))
    return out if isinstance(counts, torch.Tensor) else out.numpy()


def surface_voxels(semantic: np.ndarray, height: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    """B0: [R, R, R] bool, the ss_res^3 voxels that contain a map pixel's surface (inside the box, or the top outline)."""
    R, P = spec.ss_res, spec.px_per_col
    semantic, height, nodata = _check_maps(semantic, height, spec)
    k = map_to_xy(observed_surface(semantic, height, nodata, spec))
    ix = np.arange(spec.map_res) // P
    inside = (k >= 0) & (k < R)
    occ = np.zeros((R, R, R), dtype=bool)
    xs, ys = np.nonzero(inside)
    occ[ix[xs], ix[ys], k[xs, ys]] = True
    return occ


def gt_layout_agreement(occ: np.ndarray, semantic: np.ndarray, height: np.ndarray, spec: LayoutSpec) -> Dict[str, float]:
    """
    Where the GT occupancy [R, R, R] lies against the layout of its maps, per ss_res^3 column using the
    highest surface voxel of the column's pixels: shares of GT voxels in known air (more than one voxel
    above it, or in a column without any surface in / above the box), at the surface voxel, and in the
    unknown region below it. Known air > 0 means geometry the top-down maps cannot see (e.g. walls of an
    open-top structure), or a map / mesh mismatch. An above-box column with a top-outline pixel has its surface at
    the top voxel.
    """
    R, P = spec.ss_res, spec.px_per_col
    semantic, height, nodata = _check_maps(semantic, height, spec)
    k = map_to_xy(surface_voxel(height, spec)).reshape(R, P, R, P).max((1, 3))  # [R, R]
    outline = map_to_xy(top_outline(semantic, height, nodata, spec).reshape(R, P, R, P).any((1, 3)))
    k = np.where((k >= R) & outline, R - 1, k)
    xs, ys, zs = np.nonzero(occ)
    n = max(len(xs), 1)
    kt = k[xs, ys]
    return {
        "gt_air_frac": float(((kt < 0) | (zs > kt + 1)).sum() / n),
        "gt_surface_frac": float(((kt >= 0) & (np.abs(zs - np.minimum(kt, R - 1)) <= 1) & (kt < R)).sum() / n),
        "gt_unknown_frac": float(((kt >= 0) & (zs < kt - 1)).sum() / n),
    }


def layout_from_maps(semantic: np.ndarray, height: np.ndarray, spec: LayoutSpec, with_ss64: bool = False) -> Dict[str, np.ndarray]:
    col_cls, col_h = column_layout(semantic, height, spec)
    out = {
        "layout_ss": layout_counts(semantic, height, spec),  # [n_layout, r, r, r] uint16, sums to cell_count
        "col_cls": col_cls,  # [R, R] uint8
        "col_h": col_h,  # [R, R] float32
        "surface": np.argwhere(surface_voxels(semantic, height, spec)).astype(np.uint8),  # [N, 3] B0 voxels
    }
    if with_ss64:  # [n_layout, 64, 64, 64] uint8, sums to 64 per voxel (layout_counts res = ss_res)
        out["layout_ss64"] = layout_counts(semantic, height, spec, res=spec.ss_res)
    return out


def layout_res_of(model_or_cfg) -> int:
    """Layout grid of a layout SS flow model or its config: 16 (latent grid, E1-2) or 64 (S1v2 Arm 2, 'ss_enc')."""
    if not isinstance(model_or_cfg, dict):
        return int(getattr(model_or_cfg, "layout_res", None) or 16)
    lay = model_or_cfg.get("layout") or {}
    return int(lay.get("layout_res") or (64 if lay.get("encoder") == "ss_enc" else 16))


def layout_input_from_maps(semantic: np.ndarray, height: np.ndarray, spec: LayoutSpec, mode: str = "onehot",
                           res: Optional[int] = None) -> torch.Tensor:
    """The SS flow's layout input [C, r, r, r] straight from maps, at the model's layout grid (16 or 64)."""
    return layout_counts_to_input(torch.from_numpy(layout_counts(semantic, height, spec, res=res).astype(np.int32)), spec, mode)


LAYOUT_MODES = ("onehot", "surface3")


def layout_counts_to_input(counts: torch.Tensor, spec: LayoutSpec, mode: str = "onehot") -> torch.Tensor:
    """
    Integer counts [..., n_layout, r, r, r] -> float fractions fed to the model (sum to 1 per cell).
        onehot:   the n_layout channels (classes incl. empty, + unknown).
        surface3: 3 channels, surface (all non-empty classes merged) / unknown / empty (E1-2-h).
    """
    assert counts.shape[-4] == spec.n_layout, f"layout has {counts.shape[-4]} labels, spec says {spec.n_layout}"
    frac = counts.float() / float(layout_cell_count(spec, counts.shape[-1]))  # 16^3: / cell_count; 64^3: / 64
    if mode == "onehot":
        return frac
    if mode == "surface3":
        E, U = spec.empty_label, spec.unknown_label
        surf = frac[..., E + 1 : U, :, :, :].sum(-4, keepdim=True)
        return torch.cat([surf, frac[..., U : U + 1, :, :, :], frac[..., E : E + 1, :, :, :]], -4)
    raise ValueError(f"Unknown layout mode: {mode} (expected one of {LAYOUT_MODES})")


def layout_channels(mode: str, spec: LayoutSpec) -> int:
    if mode == "onehot":
        return spec.n_layout
    if mode == "surface3":
        return 3
    raise ValueError(f"Unknown layout mode: {mode} (expected one of {LAYOUT_MODES})")


# ---------------------------------------------------------------------------------------------
# Augmentation: dihedral group D4 acting on the horizontal (x, y) plane
# ---------------------------------------------------------------------------------------------

NUM_D4 = 8


def d4_transform(t: torch.Tensor, k: int) -> torch.Tensor:
    """
    Apply element k (0-7) of D4 to the last three dims [x, y, z] of t: k % 4 quarter turns about z,
    preceded by a mirror of x when k >= 4. k = 0 is the identity.
    """
    if k >= 4:
        t = torch.flip(t, dims=(-3,))
    return torch.rot90(t, k % 4, dims=(-3, -2))


def d4_transform_np(a: np.ndarray, k: int) -> np.ndarray:
    if k >= 4:
        a = np.flip(a, axis=-3)
    return np.ascontiguousarray(np.rot90(a, k % 4, axes=(-3, -2)))


def d4_transform_2d_np(a: np.ndarray, k: int) -> np.ndarray:
    """Same as d4_transform_np for [x, y] column maps."""
    return d4_transform_np(a[..., None], k)[..., 0]


# ---------------------------------------------------------------------------------------------
# Occupancy helpers
# ---------------------------------------------------------------------------------------------


def coords_to_dense(coords: np.ndarray, res: int) -> np.ndarray:
    occ = np.zeros((res, res, res), dtype=bool)
    if len(coords):
        occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return occ


# ---------------------------------------------------------------------------------------------
# Metrics (ss_res^3 occupancy vs. GT, scored against the input layout)
# ---------------------------------------------------------------------------------------------


def _dilate(occ: torch.Tensor, r: int = 1) -> torch.Tensor:
    return F.max_pool3d(occ.float()[:, None], 2 * r + 1, 1, r)[:, 0] > 0


def column_states(col_cls: torch.Tensor, col_h: torch.Tensor, spec: LayoutSpec):
    """
    Column states of a box from its column summary ([..., R, R]):
        inside: the surface is in the box (voxel k_top), unknown below it, empty above it;
        above:  the surface is above the box top, the whole column is unknown;
        empty:  no surface in or above the box, the whole column is known air.
    Returns (inside, above, empty, k_top) with k_top clipped to [0, R - 1].
    """
    empty = col_cls == spec.empty_label
    h = torch.nan_to_num(col_h, nan=-1.0)
    above = ~empty & (h >= spec.extent_m)
    inside = ~empty & ~above
    k_top = torch.clamp(torch.floor(h / spec.voxel_m), 0, spec.ss_res - 1).long()
    return inside, above, empty, k_top


@torch.no_grad()
def ss_metric_counts(
    pred: torch.Tensor,
    gt: torch.Tensor,
    col_cls: torch.Tensor,
    col_h: torch.Tensor,
    spec: LayoutSpec,
) -> Dict[str, np.ndarray]:
    """
    Per-chunk sufficient statistics for the SS metrics.

    Args:
        pred, gt: [B, R, R, R] bool occupancy.
        col_cls:  [B, R, R] long, column labels (column_layout; 0 = empty).
        col_h:    [B, R, R] float, column height above the box floor in metres (NaN for empty).

    Returns a dict of numpy arrays with leading dim B (see aggregate_ss_metrics), C = n_layout:
        inter/union [B, C]           per input-column class (overall = sum over classes)
        below_inter/below_union [B, C]  voxels of the unknown region: under the surface voxel of inside
                                     columns and the whole of above-box columns
        prec_hit, pred_n, rec_hit, gt_n [B]  F-score with a 1-voxel tolerance
        h_abs_err [B, C], h_n [B, C], h_missing [B, C]  top-surface height error per class (m), inside columns
        viol_n, pred_non_empty_n [B]  predicted voxels in known air (above the surface of inside columns and
                                     anywhere in empty columns) / all predicted voxels
    """
    pred = pred.bool()
    gt = gt.bool()
    device = pred.device
    col_cls = col_cls.long().to(device)
    col_h = col_h.float().to(device)
    R = spec.ss_res

    z = torch.arange(R, device=device).view(1, 1, 1, -1)
    inside, above_box, empty, k_top = column_states(col_cls, col_h, spec)
    below = ((z < k_top[..., None]) & inside[..., None]) | above_box[..., None]  # unknown region
    air = ((z > k_top[..., None]) & inside[..., None]) | empty[..., None]  # known air

    cls_onehot = F.one_hot(col_cls, spec.n_layout).bool()  # [B, R, R, C]

    inter = pred & gt
    union = pred | gt

    def per_class(vol):  # [B, R, R, R] -> [B, C]
        col_counts = vol.sum(-1)  # [B, R, R]
        return (col_counts[..., None] * cls_onehot).sum((1, 2))

    out = {
        "inter": per_class(inter),
        "union": per_class(union),
        "below_inter": per_class(inter & below),
        "below_union": per_class(union & below),
    }

    pred_d = _dilate(pred)
    gt_d = _dilate(gt)
    out["prec_hit"] = (pred & gt_d).flatten(1).sum(1)
    out["pred_n"] = pred.flatten(1).sum(1)
    out["rec_hit"] = (gt & pred_d).flatten(1).sum(1)
    out["gt_n"] = gt.flatten(1).sum(1)

    # top surface: highest predicted voxel per column, voxel centre in metres
    has_pred = pred.any(-1)  # [B, R, R]
    top_idx = R - 1 - torch.argmax(pred.flip(-1).int(), dim=-1)
    top_h = (top_idx.float() + 0.5) * spec.voxel_m
    err = torch.where(inside & has_pred, (top_h - col_h).abs(), torch.zeros_like(col_h))
    out["h_abs_err"] = (err[..., None] * cls_onehot).sum((1, 2))
    out["h_n"] = ((inside & has_pred)[..., None] & cls_onehot).sum((1, 2))
    out["h_missing"] = ((inside & ~has_pred)[..., None] & cls_onehot).sum((1, 2))

    out["viol_n"] = (pred & air).flatten(1).sum(1)
    out["pred_non_empty_n"] = pred.flatten(1).sum(1)

    return {k: v.detach().cpu().double().numpy() for k, v in out.items()}


def _safe_div(a, b, empty=np.nan):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.where(b > 0, a / np.maximum(b, 1e-12), empty)


def per_chunk_metrics(c: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Headline metrics per chunk from ss_metric_counts output (each [N])."""
    inter = c["inter"].sum(-1)
    union = c["union"].sum(-1)
    p = _safe_div(c["prec_hit"], c["pred_n"], 0.0)
    r = _safe_div(c["rec_hit"], c["gt_n"], 0.0)
    return {
        "iou": _safe_div(inter, union, 1.0),
        "fscore": _safe_div(2 * p * r, p + r, 0.0),
        "precision": p,
        "recall": r,
        "height_mae": _safe_div(c["h_abs_err"].sum(-1), c["h_n"].sum(-1)),
        "height_missing_rate": _safe_div(c["h_missing"].sum(-1), c["h_missing"].sum(-1) + c["h_n"].sum(-1)),
        "empty_above_rate": _safe_div(c["viol_n"], c["pred_non_empty_n"], 0.0),
        "below_iou": _safe_div(c["below_inter"].sum(-1), c["below_union"].sum(-1)),
    }


def aggregate_ss_metrics(
    counts: Sequence[Dict[str, np.ndarray]], spec: LayoutSpec, mask: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Aggregate a list of ss_metric_counts outputs.
    - Headline metrics are means over chunks (NaN-aware).
    - Per-class metrics (by input column class, named after spec.layout_names) pool the counts over
      chunks, because most chunks do not contain every class.
    """
    c = {k: np.concatenate([x[k] for x in counts], 0) for k in counts[0].keys()}
    if mask is not None:
        c = {k: v[mask] for k, v in c.items()}
    n = len(c["pred_n"])
    res: Dict[str, float] = {"n_chunks": float(n)}
    if n == 0:
        return res
    for k, v in per_chunk_metrics(c).items():
        res[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    for i, name in enumerate(spec.layout_names):
        res[f"iou/{name}"] = float(_safe_div(c["inter"][:, i].sum(), c["union"][:, i].sum()))
        res[f"below_iou/{name}"] = float(_safe_div(c["below_inter"][:, i].sum(), c["below_union"][:, i].sum()))
        if i not in (spec.empty_label, spec.unknown_label):
            res[f"height_mae/{name}"] = float(_safe_div(c["h_abs_err"][:, i].sum(), c["h_n"][:, i].sum()))
    return res


# ---------------------------------------------------------------------------------------------
# Report subsets (defined by chunk tags)
# ---------------------------------------------------------------------------------------------


def subset_mask(tags: Sequence[Sequence[str]], expr: str) -> np.ndarray:
    """Chunks selected by a subset expression: "<tag>" or "not:<tag>"."""
    if expr.startswith("not:"):
        t = expr[len("not:") :]
        return np.array([t not in ts for ts in tags], dtype=bool)
    return np.array([expr in ts for ts in tags], dtype=bool)


def aggregate_subsets(
    counts: Sequence[Dict[str, np.ndarray]],
    spec: LayoutSpec,
    tags: Sequence[Sequence[str]],
    subsets: Dict[str, str],
) -> Dict[str, Dict[str, float]]:
    """{"all": ..., <name>: ...} for every subset {name: expr} that selects at least one chunk."""
    res = {"all": aggregate_ss_metrics(counts, spec)}
    for name, expr in subsets.items():
        m = subset_mask(tags, expr)
        if m.any():
            res[name] = aggregate_ss_metrics(counts, spec, m)
    return res


def select_eval_chunks(names: Sequence[str], num: int, seed: int = 0) -> List[str]:
    """Fixed eval subset: num chunks drawn from the sorted names with RandomState(seed), then sorted."""
    names = sorted(names)
    if num >= len(names):
        return names
    return sorted(np.random.RandomState(seed).choice(names, num, replace=False).tolist())


EVAL_SPARSE_FILL = 0.25  # an upper box is "sparse" below this share of top-view columns with a surface


def chunk_strata(root: str, names: Sequence[str], tags: Sequence[Sequence[str]], spec: LayoutSpec) -> List[Tuple[str, str]]:
    """
    (height, label) stratum of every chunk, from its tags and <root>/<name>/layout_cols.npz:
    height = box level "z0" / "z1" / "z2" / "z3+" (tag box:<k>, 0 without one); an upper box (k >= 1) adds
    "_sparse" (fewer than EVAL_SPARSE_FILL of its 64^2 columns have a surface in or above the box) or "_full";
    label = the most common class of col_cls, empty and unknown excluded ("empty" if nothing else).
    """
    out = []
    for n, ts in zip(names, tags):
        k = next((int(t[4:]) for t in ts if t.startswith("box:")), 0)
        cls = np.load(os.path.join(root, n, "layout_cols.npz"))["col_cls"].ravel()
        height = f"z{k}" if k < 3 else "z3+"
        if k > 0:
            height += "_sparse" if (cls != 0).mean() < EVAL_SPARSE_FILL else "_full"
        area = np.bincount(cls, minlength=spec.unknown_label + 1)
        area[[0, spec.unknown_label]] = 0
        out.append((height, spec.label_names[int(np.argmax(area))] if area.any() else "empty"))
    return out


def _allocate(sizes: Dict[Tuple[str, str], int], num: int) -> Dict[Tuple[str, str], int]:
    """
    num draws over the (height, label) cells: proportional to the cell sizes (largest remainder), then every
    height and every label with chunks gets at least one draw, moved from the cell furthest above its quota
    that keeps one (as long as such a cell exists).
    """
    total = sum(sizes.values())
    if num >= total:
        return dict(sizes)
    keys = sorted(sizes)
    quota = {c: num * sizes[c] / total for c in keys}
    alloc = {c: int(quota[c]) for c in keys}
    for c in sorted(keys, key=lambda c: (alloc[c] - quota[c], -sizes[c]))[: num - sum(alloc.values())]:
        alloc[c] += 1
    for axis in (0, 1):
        values = sorted({c[axis] for c in keys}, key=lambda v: (-sum(sizes[c] for c in keys if c[axis] == v), v))
        for v in values:
            cells = [c for c in keys if c[axis] == v]
            if any(alloc[c] for c in cells):
                continue
            donors = [c for c in keys if alloc[c] >= 2]
            if not donors:
                break
            alloc[max(donors, key=lambda c: alloc[c] - quota[c])] -= 1
            alloc[max(cells, key=lambda c: sizes[c])] += 1
    return alloc


def select_eval_chunks_stratified(
    names: Sequence[str],
    tags: Sequence[Sequence[str]],
    num: int,
    seed: int = 0,
    group_prefix: str = "dataset:",
    strata: Optional[Sequence[Tuple[str, str]]] = None,
) -> List[str]:
    """
    Fixed eval subset with the same number of chunks from every group (tag "<group_prefix><value>", e.g.
    dataset:hk3d_v1): num // n_groups per group (the first num % n_groups groups one more); a group smaller
    than its share gives all its chunks. Without group tags all chunks are one group.
    Inside a group: strata None = select_eval_chunks(seed); else strata[i] = (height, label) of chunk i
    (chunk_strata), and the share is split over the cells by _allocate, each cell drawn with
    select_eval_chunks(seed).
    """
    groups: Dict[str, List[str]] = {}
    for n, ts in zip(names, tags):
        g = next((t for t in ts if t.startswith(group_prefix)), None)
        if g is not None:
            groups.setdefault(g, []).append(n)
    if len(groups) <= 1:
        groups = {"": list(names)}
    stratum = None if strata is None else dict(zip(names, strata))
    keys = sorted(groups)
    out = []
    for i, g in enumerate(keys):
        share = num // len(keys) + (1 if i < num % len(keys) else 0)
        if stratum is None:
            out += select_eval_chunks(groups[g], share, seed)
            continue
        cells: Dict[Tuple[str, str], List[str]] = {}
        for n in groups[g]:
            cells.setdefault(stratum[n], []).append(n)
        alloc = _allocate({c: len(v) for c, v in cells.items()}, share)
        for c in sorted(cells):
            out += select_eval_chunks(cells[c], alloc[c], seed)
    return sorted(out)


def write_eval_subset(samples_dir: str, names: Sequence[str], info: Dict) -> None:
    """
    Write <samples_dir>/eval_subset.json ({**info, "chunks": names}). If an earlier eval_subset.json lists other
    chunks (a resumed run with another subset), reference.json is moved to reference.stale.json so that the
    reference lines are recomputed on the new subset; best.json / eval_history.jsonl keep the old scores.
    """
    path = os.path.join(samples_dir, "eval_subset.json")
    if os.path.exists(path) and json.load(open(path)).get("chunks") != list(names):
        ref = os.path.join(samples_dir, "reference.json")
        if os.path.exists(ref):
            os.replace(ref, os.path.join(samples_dir, "reference.stale.json"))
        print(f"Eval subset changed ({path}): reference lines recomputed; earlier scores in best.json / eval_history.jsonl are on the old subset.")
    with open(path, "w") as f:
        json.dump({**info, "chunks": list(names)}, f, indent=1)


def selection_score(metrics: Dict[str, Dict[str, float]], key: str, mode: str = "macro", group_prefix: str = "dataset:") -> float:
    """
    Checkpoint-selection score from aggregate_subsets output: "all" = metrics["all"][key]; "macro" = the
    mean of metrics[<group>][key] over the group subsets (dataset:<name>), or "all" if there are none.
    """
    if mode == "macro":
        vals = [v[key] for s, v in metrics.items() if s.startswith(group_prefix) and np.isfinite(v.get(key, np.nan))]
        if vals:
            return float(np.mean(vals))
    elif mode != "all":
        raise ValueError(f"unknown selection mode {mode} (all | macro)")
    return float(metrics["all"][key])


def select_vis_chunks(
    names: Sequence[str], tags: Sequence[Sequence[str]], num: int = 8, seed: int = 0, group_prefix: Optional[str] = None
) -> List[str]:
    """
    Chunks to visualise / export in the final evaluations: one random chunk per group (tag "<group_prefix><value>",
    e.g. town:Town03), then random other chunks up to num, all drawn with RandomState(seed) over the sorted names;
    returned sorted. More groups than num: num random groups. No group tags (e.g. SUM): a plain random draw.
    group_prefix None: "dataset:" if the chunks carry dataset tags (mixed store), else "town:".
    """
    if group_prefix is None:
        group_prefix = "dataset:" if any(t.startswith("dataset:") for ts in tags for t in ts) else "town:"
    order = sorted(range(len(names)), key=lambda i: names[i])
    rng = np.random.RandomState(seed)
    groups: Dict[str, List[int]] = {}
    for i in order:
        g = next((t[len(group_prefix) :] for t in tags[i] if t.startswith(group_prefix)), None)
        if g is not None:
            groups.setdefault(g, []).append(i)
    keys = sorted(groups)
    if len(keys) > num:
        keys = sorted(rng.choice(keys, num, replace=False).tolist())
    picked = [groups[g][rng.randint(len(groups[g]))] for g in keys]
    rest = [i for i in order if i not in set(picked)]
    k = min(num - len(picked), len(rest))
    if k > 0:
        picked += rng.choice(rest, k, replace=False).tolist()
    return sorted(names[i] for i in picked)


# ---------------------------------------------------------------------------------------------
# Visualisation: top-down maps (+y up)
# ---------------------------------------------------------------------------------------------

# viridis, 9 anchor points (matplotlib is not installed in the training env)
_VIRIDIS = np.array(
    [
        [68, 1, 84],
        [71, 44, 122],
        [59, 81, 139],
        [44, 113, 142],
        [33, 144, 141],
        [39, 173, 129],
        [92, 200, 99],
        [170, 220, 50],
        [253, 231, 37],
    ],
    dtype=np.float32,
)


def colorize_height(h_xy: np.ndarray, vmax: float) -> np.ndarray:
    """[x, y] height in metres (NaN = nothing) -> [rows, cols, 3] uint8 image, +y up."""
    h = xy_to_map(h_xy)
    t = np.clip(np.nan_to_num(h, nan=0.0) / vmax, 0, 1) * (len(_VIRIDIS) - 1)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(_VIRIDIS) - 1)
    w = (t - lo)[..., None]
    img = (_VIRIDIS[lo] * (1 - w) + _VIRIDIS[hi] * w).astype(np.uint8)
    img[~np.isfinite(h)] = 40
    return img


def colorize_classes(cls_xy: np.ndarray, spec: LayoutSpec) -> np.ndarray:
    return spec.palette[xy_to_map(cls_xy)]


def occupancy_top_height(occ: np.ndarray, voxel_m: float) -> np.ndarray:
    """[R, R, R] bool -> [R, R] top voxel-centre height in metres, NaN for empty columns."""
    has = occ.any(-1)
    top = occ.shape[-1] - 1 - np.argmax(occ[..., ::-1], axis=-1)
    h = (top + 0.5) * voxel_m
    return np.where(has, h, np.nan).astype(np.float32)


PC_COLORS = {"correct": (170, 170, 170), "extra": (230, 60, 60), "missed": (50, 110, 230)}


def occupancy_diff_points(pred: np.ndarray, gt: np.ndarray, voxel_m: float) -> np.ndarray:
    """[R, R, R] bool pred / GT -> [N, 6] point cloud (voxel centres in metres, z up; RGB 0-255) of the
    occupied voxels of either: gray = in both, red = pred only (extra), blue = GT only (missed)."""
    pts = []
    for mask, key in ((pred & gt, "correct"), (pred & ~gt, "extra"), (~pred & gt, "missed")):
        ijk = np.argwhere(mask)
        rgb = np.broadcast_to(np.asarray(PC_COLORS[key], np.float32), (len(ijk), 3))
        pts.append(np.concatenate([(ijk + 0.5) * voxel_m, rgb], 1))
    return np.concatenate(pts, 0).astype(np.float32)


def upscale(img: np.ndarray, s: int = 4) -> np.ndarray:
    return np.repeat(np.repeat(img, s, 0), s, 1)
