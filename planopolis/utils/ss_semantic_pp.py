"""
Post-processing of P2 voxel semantics with the input top-down layout (road / ground).

Rule: a voxel that is visible from top-down (the top occupied voxel of its column) and that P2 labels road or ground
takes the layout's road / ground label: the majority of road vs ground pixels of the semantic map under that voxel
column (block="majority", tie -> road; block="pure": only columns with road or ground pixels but not both). Other
classes and hidden voxels never change, and a column with no road / ground pixel keeps P2's label.

On 10 mix3_v2 val high-rise columns (S1v2 Arm 2 voxels, P2 x0_layout step 15000), against the GT after the
2026-12-02 HK road/Terrain relabel: HK visible road/ground voxels .888 -> .974 (1,431 fixed, 118 broken), HK road
.640 -> .748; CARLA .996 -> 1.000.

Entry points:
    road_ground_from_layout(coords, labels, semantic, col_cls, col_h)  hard labels of one box (store / chunk maps)
    road_ground_rows(Q, coords, tgt, ...)                               class-probability rows (soft): the road + ground
                                                                        mass moves to the target class, so the argmax
                                                                        follows the hard rule and other classes keep theirs
    scene_targets(canvas, origin_m, voxel_m, nx, ny)                    per voxel column target of a generate_scene canvas
    rg_ids(label_names)                                                 (head road, head ground, map road, map ground)
"""
from typing import Optional, Sequence, Tuple

import numpy as np


def rg_ids(label_names: Sequence[str]) -> Optional[Tuple[int, int, int, int]]:
    """(head road, head ground, map road, map ground) ids of a label set whose id 0 is empty (head id = map id - 1);
    None if the set has no road / ground."""
    names = list(label_names)
    if "road" not in names or "ground" not in names:
        return None
    mr, mg = names.index("road"), names.index("ground")
    return mr - 1, mg - 1, mr, mg


def column_inside(col_cls: np.ndarray, col_h: np.ndarray, extent_m: float, empty_label: int = 0) -> np.ndarray:
    """[R, R] bool: the column's surface lies in the box (column_states 'inside' of layout_ss_utils, numpy)."""
    h = np.nan_to_num(col_h, nan=-1.0)
    return (col_cls != empty_label) & (h >= 0) & (h < extent_m)


def _blocks(s_xy: np.ndarray, nx: int, ny: int, p: int, map_road: int, map_ground: int) -> Tuple[np.ndarray, np.ndarray]:
    b = s_xy[: nx * p, : ny * p].reshape(nx, p, ny, p)
    return (b == map_road).sum((1, 3)), (b == map_ground).sum((1, 3))


def block_road_ground(semantic: np.ndarray, res: int, map_road: int = 1, map_ground: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    semantic: [M, M] map (row 0 = +y edge, map order). Returns ([R, R], [R, R]) road / ground pixel counts per voxel
    column in (x, y) volume order.
    """
    M = semantic.shape[0]
    assert semantic.shape == (M, M) and M % res == 0, (semantic.shape, res)
    s = np.ascontiguousarray(np.swapaxes(semantic, 0, 1)[:, ::-1])  # layout_ss_utils.map_to_xy
    return _blocks(s, res, res, M // res, map_road, map_ground)


def targets(nr: np.ndarray, ng: np.ndarray, road: int, ground: int, block: str = "majority") -> np.ndarray:
    """Per voxel column target head id (-1 = keep P2's label) from road / ground pixel counts."""
    assert block in ("majority", "pure"), block
    tgt = np.where(nr + ng == 0, -1, np.where(nr >= ng, road, ground))
    if block == "pure":
        tgt = np.where((nr > 0) & (ng > 0), -1, tgt)
    return tgt


def scene_targets(canvas, origin_m: Sequence[float], voxel_m: float, nx: int, ny: int, road: int, ground: int,
                  map_road: int, map_ground: int, block: str = "majority") -> np.ndarray:
    """
    [nx, ny] per voxel column target head id (-1 = none) of a scene grid whose lower corner is origin_m (x, y in the
    canvas frame) with voxel_m voxels, from the canvas semantic map (scene_canvas.SceneCanvas; pixels outside -> none).
    """
    p = voxel_m / canvas.px_m
    if not (abs(p - round(p)) < 1e-6 and round(p) >= 1):
        raise ValueError(f"voxel {voxel_m} m is not a whole number of canvas pixels ({canvas.px_m} m)")
    p = int(round(p))
    n = max(nx, ny) * p
    sem, _ = canvas.crop(float(origin_m[0]), float(origin_m[1]), n)
    s = np.ascontiguousarray(np.swapaxes(sem, 0, 1)[:, ::-1])  # map order -> (x, y)
    nr, ng = _blocks(s, nx, ny, p, map_road, map_ground)
    return targets(nr, ng, road, ground, block)


def top_visible(coords: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """[N] bool: the voxel is the top occupied voxel of its (x, y) column among coords."""
    c = np.asarray(coords).astype(np.int64)
    top = np.full((nx, ny), -1, np.int64)
    np.maximum.at(top, (c[:, 0], c[:, 1]), c[:, 2])
    return c[:, 2] == top[c[:, 0], c[:, 1]]


def relabel_mask(coords: np.ndarray, labels: np.ndarray, tgt: np.ndarray, road: int, ground: int,
                 valid_cols: Optional[np.ndarray] = None, valid: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(mask [N]: voxels the rule relabels, target [N]) for voxels coords [N, 3] with labels [N] and column targets tgt."""
    c = np.asarray(coords).astype(np.int64)
    if len(c) == 0:
        return np.zeros(0, bool), np.zeros(0, np.int64)
    x, y = c[:, 0], c[:, 1]
    t = tgt[x, y]
    m = top_visible(c, *tgt.shape) & ((labels == road) | (labels == ground)) & (t >= 0) & (t != labels)
    if valid_cols is not None:
        m &= valid_cols[x, y]
    if valid is not None:
        m &= valid
    return m, t


def road_ground_from_layout(
    coords: np.ndarray,
    labels: np.ndarray,
    semantic: np.ndarray,
    col_cls: np.ndarray,
    col_h: np.ndarray,
    *,
    res: int = 64,
    extent_m: float = 50.0,
    road: int = 0,
    ground: int = 1,
    map_road: int = 1,
    map_ground: int = 2,
    empty_label: int = 0,
    block: str = "majority",
    counts: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hard labels of one box.
    Args:
        coords: [N, 3] voxel coords (x, y, z) of one box, z up; labels: [N] P2 labels (ids `road` / `ground` for those).
        semantic: [M, M] layout semantic map of the box (map ids, `map_road` / `map_ground`).
        col_cls, col_h: [R, R] column class / height above the box floor (m, NaN = empty), x, y order; only voxels of
            columns whose surface lies inside the box are relabelled (the box top is not a visible surface).
        counts: optional precomputed block_road_ground(semantic, res).
    Returns (new labels [N], changed mask [N]).
    """
    labels = np.asarray(labels)
    out = labels.copy()
    nr, ng = counts if counts is not None else block_road_ground(semantic, res, map_road, map_ground)
    m, t = relabel_mask(coords, labels, targets(nr, ng, road, ground, block), road, ground,
                        valid_cols=column_inside(col_cls, col_h, extent_m, empty_label))
    out[m] = t[m].astype(out.dtype)
    return out, m


def road_ground_rows(Q, coords: np.ndarray, tgt: np.ndarray, road: int, ground: int,
                     valid_cols: Optional[np.ndarray] = None, valid_rows: Optional[np.ndarray] = None):
    """
    Class-probability rows Q [N, C] (numpy or torch, rows aligned with coords [N, 3]): rows the rule relabels (argmax
    road / ground, top-visible, target != argmax) get their road + ground mass on the target class (the other class 0).
    Rows with no mass (sum 0) are never relabelled. Returns (new Q (same type / device), changed mask [N] numpy bool).
    """
    is_t = not isinstance(Q, np.ndarray)
    Qn = Q.detach().float().cpu().numpy() if is_t else np.asarray(Q, np.float32)
    has = Qn.sum(1) > 0
    if valid_rows is not None:
        has &= valid_rows
    lab = Qn.argmax(1) if len(Qn) else np.zeros(0, np.int64)
    m, t = relabel_mask(coords, lab, tgt, road, ground, valid_cols=valid_cols, valid=has)
    if not m.any():
        return Q, m
    idx = np.nonzero(m)[0]
    mass = Qn[idx, road] + Qn[idx, ground]
    to_road = t[idx] == road
    if is_t:
        import torch

        Q = Q.clone()
        i = torch.as_tensor(idx, device=Q.device)
        mass_t = torch.as_tensor(mass, device=Q.device, dtype=Q.dtype)
        tr = torch.as_tensor(to_road, device=Q.device)
        Q[i, road] = torch.where(tr, mass_t, torch.zeros_like(mass_t))
        Q[i, ground] = torch.where(tr, torch.zeros_like(mass_t), mass_t)
    else:
        Q = Qn.copy()
        Q[idx, road] = np.where(to_road, mass, 0.0)
        Q[idx, ground] = np.where(to_road, 0.0, mass)
    return Q, m
