"""
Scene canvas: the layout maps of a whole scene (larger than one chunk), the input of the extendable
scene generation (generate_scene.py, planopolis/utils/scene_gen.py).

A canvas is a semantic map and an ABSOLUTE height map on one pixel grid in a scene frame (metres, x = map
columns, y = up the map, z up), in the standard map orientation of layout_ss_utils (row 0 = the +y edge):

    canvas.json   {"px_m": pixel edge (m), "origin": [x, y] of the lower-left map corner (left edge of
                   column 0, bottom edge of the last row), "labels": [...], "source": {...}}
    semantic.png  uint16, label id + 1 (0 = no map data)    (the store's label ids: unified, 0 = empty)
    height.npy    float32 [H, W], top-surface z in the scene frame (m), NaN = no surface / no map data

A generation window is cropped from the canvas by world position; its heights are made relative to the
window's floor. So any canvas works whose pixel edge is the chunk maps' (spec.extent_m / spec.map_res) and
whose origin lies on that pixel grid; canvases cut from a dataset (canvas_from_chunks) always do.

canvas_from_chunks stitches the chunks of a dataset that overlap a region (adapter.chunk_origin gives
their positions): every canvas pixel takes the nearest pixel of the chunk whose centre is closest
(overlapping chunks: the most central one wins). Pixels no chunk covers have no map data. Stacked boxes of
one column (same footprint, different floors) give the same maps, so each footprint is read once; their
meshes are cut at the middle of their z overlap.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .layout_ss_utils import LayoutSpec

CANVAS_FILE = "canvas.json"


@dataclass
class SceneCanvas:
    semantic: np.ndarray  # [H, W] int32, -1 = unknown, row 0 = +y edge
    height: np.ndarray  # [H, W] float32, absolute z (m), NaN = unknown
    px_m: float
    origin: Tuple[float, float]  # (x, y) of the lower-left corner
    meta: Dict = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.semantic.shape

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """(x0, y0, x1, y1) in metres."""
        H, W = self.shape
        return (self.origin[0], self.origin[1], self.origin[0] + W * self.px_m, self.origin[1] + H * self.px_m)

    def _px(self, v: float, axis: int) -> int:
        p = (v - self.origin[axis]) / self.px_m
        assert abs(p - round(p)) < 1e-3, f"{v} m is not on the canvas pixel grid (origin {self.origin}, px {self.px_m} m)"
        return int(round(p))

    def crop(self, x0: float, y0: float, n_px: int) -> Tuple[np.ndarray, np.ndarray]:
        """The n_px x n_px maps whose lower-left corner is (x0, y0), standard orientation, unknown outside the canvas."""
        H, W = self.shape
        c0 = self._px(x0, 0)
        r1 = H - self._px(y0, 1)  # one past the bottom row
        r0 = r1 - n_px
        sem = np.full((n_px, n_px), -1, np.int32)
        h = np.full((n_px, n_px), np.nan, np.float32)
        rs, re, cs, ce = max(r0, 0), min(r1, H), max(c0, 0), min(c0 + n_px, W)
        if rs < re and cs < ce:
            sem[rs - r0 : re - r0, cs - c0 : ce - c0] = self.semantic[rs:re, cs:ce]
            h[rs - r0 : re - r0, cs - c0 : ce - c0] = self.height[rs:re, cs:ce]
        return sem, h

    def lookup(self, xy: np.ndarray) -> np.ndarray:
        """Label under each point [N, 2] (m), -1 outside / unknown."""
        H, W = self.shape
        c = np.floor((xy[:, 0] - self.origin[0]) / self.px_m).astype(np.int64)
        r = H - 1 - np.floor((xy[:, 1] - self.origin[1]) / self.px_m).astype(np.int64)
        ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        out = np.full(len(xy), -1, np.int64)
        out[ok] = self.semantic[r[ok], c[ok]]
        return out

    def save(self, d: str) -> None:
        from PIL import Image

        os.makedirs(d, exist_ok=True)
        Image.fromarray((self.semantic + 1).astype(np.uint16)).save(os.path.join(d, "semantic.png"))
        np.save(os.path.join(d, "height.npy"), self.height.astype(np.float32))
        json.dump({"px_m": self.px_m, "origin": list(self.origin), **self.meta}, open(os.path.join(d, CANVAS_FILE), "w"), indent=1)

    @classmethod
    def load(cls, d: str) -> "SceneCanvas":
        from PIL import Image

        meta = json.load(open(os.path.join(d, CANVAS_FILE)))
        sem = np.array(Image.open(os.path.join(d, "semantic.png"))).astype(np.int32) - 1
        h = np.load(os.path.join(d, "height.npy")).astype(np.float32)
        assert sem.shape == h.shape, f"semantic {sem.shape} vs height {h.shape}"
        px_m, origin = float(meta.pop("px_m")), tuple(float(v) for v in meta.pop("origin"))
        return cls(sem, h, px_m, origin, meta)

    def check(self, spec: LayoutSpec) -> None:
        px = spec.extent_m / spec.map_res
        assert abs(self.px_m - px) < 1e-9, f"canvas pixel {self.px_m} m != the chunk maps' {px} m (resample the canvas)"
        if "labels" in self.meta:
            assert list(self.meta["labels"]) == list(spec.label_names), "canvas labels differ from the model's label set"
        assert self.semantic.max() < spec.n_labels, f"label {self.semantic.max()} out of range ({spec.n_labels} labels)"


# ---------------------------------------------------------------------------------------------
# From a dataset's chunks
# ---------------------------------------------------------------------------------------------


def dataset_chunks(adapter, splits: Sequence[str], scene: Optional[str] = None) -> List[Tuple[str, object, np.ndarray]]:
    """[(split, ChunkInfo, origin [3])] of every chunk with a position (of one scene, e.g. a CARLA town, if given)."""
    out = []
    for split in splits:
        for info in adapter.chunks(split):
            if scene is not None and adapter.chunk_scene(info) != scene:
                continue
            o = adapter.chunk_origin(info)
            if o is None:
                raise ValueError(f"adapter '{adapter.name}' has no chunk positions: give a canvas instead")
            out.append((split, info, np.asarray(o, np.float64)))
    return out


def find_chunk(chunks, chunk_id: str):
    for split, info, o in chunks:
        if info.id == chunk_id:
            return split, info, o
    raise KeyError(f"chunk {chunk_id} not found")


def canvas_from_chunks(
    adapter,
    spec: LayoutSpec,
    region: Tuple[float, float, float, float],
    chunks,
    with_mesh: bool = False,
    log=print,
):
    """
    Stitch the chunks overlapping region (x0, y0, x1, y1) (m, on the pixel grid) into a canvas.

    Args:
        chunks: dataset_chunks(...) of ONE scene (all splits the canvas may draw from).
        with_mesh: also stitch the chunks' meshes: each chunk's mesh is cut to its cell (the points closer
              to its centre than to any other used chunk's, the same rule as the pixels) and to the region,
              by plane slicing, so neighbouring chunks meet exactly on their bisector.

    Returns: (canvas, mesh (vertices [V, 3] scene frame, faces) or None, [chunk ids used]).
    """
    E, px = spec.extent_m, spec.extent_m / spec.map_res
    x0, y0, x1, y1 = region
    W, H = int(round((x1 - x0) / px)), int(round((y1 - y0) / px))
    sem = np.full((H, W), -1, np.int32)
    hgt = np.full((H, W), np.nan, np.float32)
    best = np.full((H, W), np.inf, np.float64)
    cx = x0 + (np.arange(W) + 0.5) * px  # pixel centres
    cy = y0 + (H - 1 - np.arange(H) + 0.5) * px  # row 0 = top

    used = [
        (split, info, o)
        for split, info, o in chunks
        if o[0] < x1 and o[0] + E > x0 and o[1] < y1 and o[1] + E > y0
    ]
    if not used:
        raise ValueError(f"no chunk overlaps region {region}")
    centres = np.array([o[:2] + E / 2 for _, _, o in used])
    meshes, recs, z0s, seen = [], [], [], set()
    for k, (split, info, o) in enumerate(used):
        footprint = (round(float(o[0]), 6), round(float(o[1]), 6))
        first = footprint not in seen  # stacked boxes of a column share the maps
        seen.add(footprint)
        if not first and not with_mesh:
            recs.append(None)
            z0s.append(o[2])
            continue
        rec = adapter.load(split, info.id)
        z0 = o[2] + float(rec.meta.get("z_offset", 0.0))  # rebase_ground shifted the chunk down by z_offset
        recs.append(rec)
        z0s.append(z0)
        cs = np.nonzero((cx >= o[0]) & (cx < o[0] + E))[0] if first else []
        rs = np.nonzero((cy >= o[1]) & (cy < o[1] + E))[0] if first else []
        if len(cs) and len(rs):
            d = (cx[None, cs] - centres[k, 0]) ** 2 + (cy[rs, None] - centres[k, 1]) ** 2
            win = d < best[np.ix_(rs, cs)]
            R = rec.semantic.shape[0]
            lc = np.clip(np.floor((cx[cs] - o[0]) / E * R).astype(np.int64), 0, R - 1)
            lr = np.clip(R - 1 - np.floor((cy[rs] - o[1]) / E * R).astype(np.int64), 0, R - 1)
            s_k = np.asarray(rec.semantic)[np.ix_(lr, lc)]
            h_k = np.asarray(rec.height, np.float32)[np.ix_(lr, lc)] + np.float32(z0)
            sub = np.ix_(rs, cs)
            sem[sub] = np.where(win, s_k, sem[sub])
            hgt[sub] = np.where(win, h_k, hgt[sub])
            best[sub] = np.where(win, d, best[sub])
        log(f"  [canvas] {info.id} ({split}) at {tuple(round(float(v), 2) for v in o)}")
    if with_mesh:
        centres3 = np.concatenate([centres, np.array(z0s)[:, None] + E / 2], 1)
        for k, ((split, info, o), rec) in enumerate(zip(used, recs)):
            meshes.append(_clip_to_cell(rec.mesh(), np.array([o[0], o[1], z0s[k]]), k, centres3, region, E))
    meta = {
        "labels": list(spec.label_names),
        "source": {"adapter": adapter.manifest(), "region": list(region), "chunks": [i.id for _, i, _ in used]},
    }
    canvas = SceneCanvas(sem, hgt, px, (x0, y0), meta)
    mesh = None
    if with_mesh:
        vs, fs, n = [], [], 0
        for v, f in meshes:
            if len(f):
                u, inv = np.unique(f, return_inverse=True)
                vs.append(v[u])
                fs.append(inv.reshape(-1, 3) + n)
                n += len(u)
        mesh = (np.concatenate(vs) if vs else np.zeros((0, 3)), np.concatenate(fs) if fs else np.zeros((0, 3), np.int64))
    return canvas, mesh, [i.id for _, i, _ in used]


def _owned_box_voxels(store_root: str, spec: LayoutSpec, chunks, chunk_ids: Sequence[str], region, origin_m: np.ndarray, shape):
    """
    Per stitched box (chunk order): (box dir, its ss_occ voxel count, sel [K] rows of its ss_occ.npz coords, scene
    voxel idx [K, 3]) of the box voxels it owns on the scene grid: those in its nearest-centre cell (footprints by
    their x / y bisectors, stacked boxes by z, as canvas_from_chunks cuts the GT meshes), the region and the grid;
    the voxel centre picks the scene voxel (boxes are not on the scene lattice: up to half a voxel of snapping).
    """
    E = spec.extent_m
    vm = E / spec.ss_res
    ids = set(chunk_ids)
    used = [(split, info, o) for split, info, o in chunks if info.id in ids]
    recs = [json.load(open(os.path.join(store_root, split, info.id, "record.json"))) for split, info, _ in used]
    lo = np.array([np.asarray(o[:2]).tolist() + [o[2] + float(rec.get("z_offset", 0.0))] for (_, _, o), rec in zip(used, recs)])
    feet, foot = np.unique(np.round(lo[:, :2], 6), axis=0, return_inverse=True)
    foot = foot.reshape(-1)
    centres = lo + E / 2
    x0, y0, x1, y1 = region
    for k, (split, info, _) in enumerate(used):
        box = os.path.join(store_root, split, info.id)
        c = np.load(os.path.join(box, "ss_occ.npz"))["coords"].astype(np.float64)
        p = lo[k] + (c + 0.5) * vm
        d_xy = ((p[:, None, :2] - (feet + E / 2)[None]) ** 2).sum(-1)
        keep = d_xy.argmin(1) == foot[k]
        stack = np.nonzero(foot == foot[k])[0]
        if len(stack) > 1:
            keep &= np.abs(p[:, None, 2] - centres[stack, 2][None]).argmin(1) == int(np.nonzero(stack == k)[0][0])
        keep &= (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
        sel = np.nonzero(keep)[0]
        idx = np.floor((p[sel] - origin_m) / vm).astype(np.int64)
        ok = ((idx >= 0) & (idx < np.array(shape))).all(1)
        yield box, len(c), sel[ok], idx[ok]


def occupancy_from_chunks(
    store_root: str,
    spec: LayoutSpec,
    chunks,
    chunk_ids: Sequence[str],
    region: Tuple[float, float, float, float],
    origin_m: np.ndarray,
    shape: Tuple[int, int, int],
    log=print,
) -> np.ndarray:
    """
    GT occupancy of a region on a scene grid, from the store's per-box ss_occ.npz (<store_root>/<split>/<id>/).

    Each box's voxels go to the scene voxel holding their centre (boxes are not on the scene lattice: up to half
    a voxel of snapping) and are kept only in the box's nearest-centre cell, the rule canvas_from_chunks cuts
    the GT meshes with (footprints by their x / y bisectors, stacked boxes by z), so overlaps are not doubled.

    Args:
        chunks: dataset_chunks(...) of the scene; chunk_ids: the boxes to use (canvas_from_chunks' list).
        origin_m: scene position of the grid's voxel (0, 0, 0) corner; shape: grid size in ss voxels.

    Returns: bool [X, Y, Z].
    """
    occ = np.zeros(shape, bool)
    n_box = n_in = n_kept = 0
    for _, n, _, idx in _owned_box_voxels(store_root, spec, chunks, chunk_ids, region, origin_m, shape):
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        n_box, n_in, n_kept = n_box + 1, n_in + n, n_kept + len(idx)
    log(f"  [GT occ] {n_box} boxes: {n_kept} of {n_in} box voxels kept -> {int(occ.sum())} scene voxels")
    return occ


def labels_from_chunks(
    store_root: str,
    spec: LayoutSpec,
    chunks,
    chunk_ids: Sequence[str],
    region: Tuple[float, float, float, float],
    origin_m: np.ndarray,
    shape: Tuple[int, int, int],
    soft: bool,
    log=print,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    GT voxel labels of a region on a scene grid (the segmented-SS oracle of generate_scene.py), on the box voxels
    occupancy_from_chunks keeps, per box as ss_semantic_infer.gt_labels_on / gt_soft_on: hard = cls_unified
    vox_label (unlabelled -> nearest labelled voxel of the box) as one-hot rows; soft = the area fractions of
    ss_semantic_utils.load_voxel_targets (unlabelled -> the nearest labelled voxel's row). Box voxels landing on
    one scene voxel are averaged.

    Returns: (coords [K, 3] int64 scene voxels, q [K, C] float32, C = spec.n_labels - 1 unified classes 1..;
    an all-zero row = a box without any label).
    """
    from .occ_perturb import dense, fill_unlabelled, soft_rows
    from .ss_semantic_utils import load_voxel_targets

    C = spec.n_labels - 1
    S = np.asarray(shape, np.int64)
    rows, keys = [], []
    for box, _, sel, idx in _owned_box_voxels(store_root, spec, chunks, chunk_ids, region, origin_m, shape):
        if not len(sel):
            continue
        c, q, lab = load_voxel_targets(box, spec)
        if soft:
            I, Q = soft_rows(c, q, lab, spec.ss_res)
            qb = Q[I[tuple(c[sel].T)]]
        else:
            L = np.zeros((spec.ss_res,) * 3, np.int64)
            L[tuple(c.T)] = np.load(os.path.join(box, "cls_unified.npz"))["vox_label"].astype(np.int64)
            L = fill_unlabelled(L, dense(c, spec.ss_res))
            lb = L[tuple(c[sel].T)]
            qb = np.zeros((len(sel), C), np.float32)
            qb[np.nonzero(lb > 0)[0], lb[lb > 0] - 1] = 1.0
        rows.append(np.asarray(qb, np.float32))
        keys.append((idx[:, 0] * S[1] + idx[:, 1]) * S[2] + idx[:, 2])
    if not rows:
        return np.zeros((0, 3), np.int64), np.zeros((0, C), np.float32)
    keys, rows = np.concatenate(keys), np.concatenate(rows)
    uk, inv, n = np.unique(keys, return_inverse=True, return_counts=True)
    q = np.zeros((len(uk), C), np.float64)
    np.add.at(q, inv.reshape(-1), rows)
    q /= n[:, None]
    coords = np.stack([uk // (S[1] * S[2]), (uk // S[2]) % S[1], uk % S[2]], 1)
    log(f"  [GT labels] {'soft' if soft else 'hard'}: {len(uk)} scene voxels, {int((q.sum(1) > 0).sum())} labelled")
    return coords, q.astype(np.float32)


def slice_plane(v: np.ndarray, f: np.ndarray, normal, point) -> Tuple[np.ndarray, np.ndarray]:
    """Keep the part of a triangle mesh on the side (x - point) . normal >= 0; cut triangles are split (winding kept)."""
    n, p = np.asarray(normal, np.float64), np.asarray(point, np.float64)
    d = (v - p) @ n
    df = d[f]
    ins = df >= 0
    k = ins.sum(1)
    vs, fs, nv = [v], [f[k == 3]], len(v)

    def cut(a, b, da, db):
        return a + (da / (da - db))[:, None] * (b - a)

    for n_in in (1, 2):
        sel = k == n_in
        if not sel.any():
            continue
        fr, dr, ir = f[sel], df[sel], ins[sel]
        # rotate (cyclically) so that the lone inside (n_in = 1) / outside (n_in = 2) vertex is first / last
        r = np.argmax(ir, 1) if n_in == 1 else (np.argmin(ir, 1) + 1) % 3
        order = (r[:, None] + np.arange(3)) % 3
        fr, dr = np.take_along_axis(fr, order, 1), np.take_along_axis(dr, order, 1)
        A, B, C = v[fr[:, 0]], v[fr[:, 1]], v[fr[:, 2]]
        m = len(fr)
        iP, iQ = nv + np.arange(m), nv + m + np.arange(m)
        if n_in == 1:  # A inside: triangle A, AB, AC
            vs += [cut(A, B, dr[:, 0], dr[:, 1]), cut(A, C, dr[:, 0], dr[:, 2])]
            fs.append(np.stack([fr[:, 0], iP, iQ], 1))
        else:  # C outside: quad A, B, BC, AC
            vs += [cut(B, C, dr[:, 1], dr[:, 2]), cut(A, C, dr[:, 0], dr[:, 2])]
            fs += [np.stack([fr[:, 0], fr[:, 1], iP], 1), np.stack([fr[:, 0], iP, iQ], 1)]
        nv += 2 * m
    f2 = np.concatenate(fs).astype(np.int64)
    used, inv = np.unique(f2, return_inverse=True)
    return np.concatenate(vs)[used], inv.reshape(-1, 3)


def _clip_to_cell(mesh, origin: np.ndarray, k: int, centres: np.ndarray, region, E: float):
    """
    Chunk mesh (local) -> (vertices in the scene frame, faces) cut to chunk k's nearest-centre cell and the region.
    centres [n, 3] (x, y, z of the box centres): chunks of other footprints are split by their x / y bisector,
    stacked boxes of the same footprint by the horizontal plane half-way between their centres.
    """
    v, f = mesh
    v, f = np.asarray(v, np.float64) + origin, np.asarray(f, np.int64)
    x0, y0, x1, y1 = region
    planes = [((1, 0, 0), (x0, 0, 0)), ((-1, 0, 0), (x1, 0, 0)), ((0, 1, 0), (0, y0, 0)), ((0, -1, 0), (0, y1, 0))]
    for j, c in enumerate(centres):
        d = centres[k] - c
        if j == k:
            continue
        if np.hypot(d[0], d[1]) < 1e-6:  # stacked box of the same column: cut in z (if they overlap)
            if 0 < abs(d[2]) < E:
                planes.append(((0.0, 0.0, d[2]), (0.0, 0.0, (centres[k][2] + c[2]) / 2)))
        elif np.hypot(d[0], d[1]) < 2 * E:  # bisector with an overlapping chunk, keep k's side
            planes.append(((d[0], d[1], 0.0), ((centres[k][0] + c[0]) / 2, (centres[k][1] + c[1]) / 2, 0.0)))
    for n, p in planes:
        if len(f) == 0:
            break
        v, f = slice_plane(v, f, n, p)
    return v, f


def preview(canvas: SceneCanvas, spec: LayoutSpec, z_range: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """[H, 2W + gap, 3] uint8: palette semantic | gray height (unknown: white / red)."""
    pal = spec.palette
    s = np.where(canvas.semantic[..., None] >= 0, pal[np.clip(canvas.semantic, 0, None)], 255).astype(np.uint8)
    h = canvas.height
    lo, hi = z_range or (np.nanmin(h) if np.isfinite(h).any() else 0.0, np.nanmax(h) if np.isfinite(h).any() else 1.0)
    g = np.clip((h - lo) / max(hi - lo, 1e-6), 0, 1)
    g = np.where(np.isfinite(h)[..., None], (np.nan_to_num(g)[..., None] * 255).repeat(3, -1), [255, 0, 0]).astype(np.uint8)
    gap = np.full((s.shape[0], 8, 3), 255, np.uint8)
    return np.concatenate([s, gap, g], 1)
