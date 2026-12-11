"""
Extendable scene generation: layout -> 3D for scenes larger than one chunk, by MultiDiffusion over
overlapping chunk-sized windows (GenRecon's full-scene pipeline, planopolis/pipelines/full_scene_images_to_3d.py
and samplers/multi_diff_orchestrator.py, carried over to the layout-conditioned E1-2 SS and E2 shape SLAT
flows). Used by generate_scene.py.

Lattice
-------
Everything lives on one world lattice of SS latent cells (spec.cell_m = extent_m / latent_res, 3.125 m for
50 m chunks): cell index c covers [o + c * cell_m, o + (c + 1) * cell_m) on each axis, o = the lattice origin
(default 0; generate_scene.py --column puts it on a dataset column's corner and floor). A window is a chunk-sized box
(latent_res cells per axis) whose lo corner is a lattice cell (ix, iy, iz), so the windows of a scene, and
of every later extension of it, share their SS latent cells (1 cell = 4 SS occupancy voxels = 2 SLAT
voxels = map_res / latent_res map pixels). The scene grid is the bounding box of the windows.

    windows   tile the region with at least `overlap` cells of overlap (GenRecon's min_overlap_factor,
              in 1/16 chunk); window floors iz per window (auto: `ground_margin` m under the window's ground,
              the training chunks have their ground 0.2-24 m above the box floor, median 9 m), all on the lattice;
              then, like the stacked boxes of the datasets, more windows on top (every r - z_overlap cells)
              while the window's map still has surfaces above its top. Each window's maps are relative to its
              own floor, so its layout says what it sees (layout_ss_utils: class / unknown / empty).
    SS        shared noise: one draw per scene latent cell; every Euler step each window predicts its
              velocity (layout CFG, the E1-2 sampler) and the velocities are averaged where windows overlap,
              in x / y and in z alike (mean; optionally boundary-sensitive or central, both 3D); one Euler step on
              the scene latent
    decode    the SS decoder is a conv net with per-location norms (translation equivariant), so the scene
              latent is decoded jointly (in tiles with a halo) -> occupancy logits; windows-only cells are kept
    SLAT      coords = the scene occupancy max-pooled to the token grid (2x for 32^3 windows, none for 64^3);
              shared noise per SLAT voxel; per step each window predicts on its voxels (E2 guidance spec, its own DINO tokens of its map crop); overlapping
              velocities are combined by `aggregate` (default "central": each voxel takes the velocity of the
              window it is most central in; GenRecon's "boundary" mean and the plain "mean" are options, but
              averaging shrinks the SLAT and the shape decoder then leaves holes: on a 3 x 3-window Town02 scene
              the mesh misses 3.5 % (mean) / 2.1 % (boundary) / 1.4 % (central) of the top surface), one Euler step
    mesh      the shape decoder runs jointly on the merged SLAT (decode_scene_mesh: the chunked recipe of
              planopolis/pipelines/joint_decode.py, groups under a voxel cap, holes filled per group on the GPU,
              merged on the CPU) -> one scene mesh; display_mesh: its remeshed / decimated copy, per group
              when it is too large for one GPU pass

Extension (inpainting constraint, as FlowEulerSampler._apply_inpainting_constraint): cells / voxels of an
earlier scene are known; after every step they are reset to (1 - t) x0 + (sigma_min + (1 - sigma_min) t) eps
with the scene's shared noise eps, so new windows grow out of the existing scene, which stays as it was.
"""

import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .layout_slat_utils import flow_timesteps, guided_velocity, hole_perimeter, postprocess_mesh, simplify_mesh
from .layout_ss_utils import LayoutSpec

# ---------------------------------------------------------------------------------------------
# Windows and the scene grid
# ---------------------------------------------------------------------------------------------


@dataclass
class Window:
    ix: int  # lattice cell of the lo corner
    iy: int
    iz: int
    coverage: float = 1.0  # fraction of known map pixels
    clipped: float = 0.0  # fraction of known pixels above the window top
    status: str = "new"  # new | known (from the scene being extended)
    level: int = 0  # position in its stack of windows (0 = the lowest)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Window":
        return cls(**d)

    def lo_m(self, spec: LayoutSpec, origin: Sequence[float] = (0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
        return (origin[0] + self.ix * spec.cell_m, origin[1] + self.iy * spec.cell_m, origin[2] + self.iz * spec.cell_m)


def snap_region(region: Sequence[float], spec: LayoutSpec, origin: Sequence[float] = (0.0, 0.0, 0.0)) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1) m -> lattice cells (cx0, cy0, cx1, cy1), grown outward, at least one window wide."""
    c = spec.cell_m
    cx0, cy0 = math.floor((region[0] - origin[0]) / c + 1e-9), math.floor((region[1] - origin[1]) / c + 1e-9)
    cx1, cy1 = math.ceil((region[2] - origin[0]) / c - 1e-9), math.ceil((region[3] - origin[1]) / c - 1e-9)
    r = spec.latent_res
    if cx1 - cx0 < r:
        cx0 -= (r - (cx1 - cx0)) // 2
        cx1 = cx0 + r
    if cy1 - cy0 < r:
        cy0 -= (r - (cy1 - cy0)) // 2
        cy1 = cy0 + r
    return cx0, cy0, cx1, cy1


def tile_axis(c0: int, c1: int, size: int, overlap: int) -> List[int]:
    """Window starts covering [c0, c1) with windows of `size` cells overlapping by at least `overlap` cells."""
    L = c1 - c0
    if L <= size:
        return [c0 + (L - size) // 2]
    stride = size - overlap
    assert stride > 0, f"overlap {overlap} must be < window size {size}"
    n = math.ceil((L - size) / stride) + 1
    return sorted({c0 + int(round(i * (L - size) / (n - 1))) for i in range(n)})


def window_maps(canvas, w: Window, spec: LayoutSpec, origin: Sequence[float] = (0.0, 0.0, 0.0)) -> Tuple[np.ndarray, np.ndarray]:
    """The window's (semantic, height above its floor) maps in the standard chunk form (-1 = no map data)."""
    x0, y0, z0 = w.lo_m(spec, origin)
    sem, h = canvas.crop(x0, y0, spec.map_res)
    return sem, (h - np.float32(z0)).astype(np.float32)


def plan_windows(
    canvas,
    spec: LayoutSpec,
    cells: Tuple[int, int, int, int],
    overlap: int = 4,
    floor="auto",
    ground_margin: float = 6.0,
    min_coverage: float = 1.0,
    log: Callable = print,
    z_overlap: int = 4,
    stack: bool = True,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> List[Window]:
    """
    Tile the lattice region `cells` with windows and give each a floor, then stack windows on top.
        floor: "auto" (per window: the window's ground (1st percentile of its heights) minus ground_margin,
               rounded down to the lattice), "shared" (one floor for all: the lowest window's auto floor),
               or a number (absolute floor in m, rounded down to the lattice).
        stack: add windows every r - z_overlap cells above a window while its map has surfaces above its top
               (z_overlap: cells shared by stacked windows; 4 = 12.5 m of 50 m windows, like the datasets'
               10 m box overlap but on the lattice).
    Windows with less than min_coverage known map pixels are dropped (GenRecon drops chunks with too few points).
    """
    r, cm = spec.latent_res, spec.cell_m
    ox, oy, oz = origin
    assert 0 <= z_overlap < r, f"z_overlap {z_overlap} must be in [0, {r})"
    cx0, cy0, cx1, cy1 = cells
    cand = []
    for iy in tile_axis(cy0, cy1, r, overlap):
        for ix in tile_axis(cx0, cx1, r, overlap):
            sem, h = canvas.crop(ox + ix * cm, oy + iy * cm, spec.map_res)
            valid = (sem >= 0) & np.isfinite(h)
            cov = float(valid.mean())
            if cov < min_coverage:
                log(f"  [windows] drop ({ix}, {iy}): map coverage {cov:.2f} < {min_coverage}")
                continue
            cand.append((ix, iy, cov, float(np.percentile(h[valid], 1)), h, valid))
    if not cand:
        raise ValueError("no window has enough map coverage")
    auto = {(ix, iy): math.floor((g - ground_margin - oz) / cm + 1e-9) for ix, iy, _, g, _, _ in cand}
    if floor == "auto":
        iz_of = auto
    elif floor == "shared":
        iz_of = {k: min(auto.values()) for k in auto}
    else:
        iz_of = {k: math.floor((float(floor) - oz) / cm + 1e-9) for k in auto}
    out = []
    for ix, iy, cov, _, h, valid in cand:
        iz0 = iz_of[(ix, iy)]
        below = float((valid & (h < oz + iz0 * cm)).sum() / max(valid.sum(), 1))
        if below > 0:
            log(f"  [windows] ({ix}, {iy}, {iz0}): {below:.1%} of the map below the lowest window's floor")
        level = 0
        while True:
            iz = iz0 + level * (r - z_overlap)
            top = oz + (iz + r) * cm
            clipped = float((valid & (h >= top)).sum() / max(valid.sum(), 1))
            out.append(Window(ix, iy, iz, cov, clipped, level=level))
            if clipped == 0 or not stack:
                break
            level += 1
        if clipped > 0:
            log(f"  [windows] ({ix}, {iy}, {iz}): {clipped:.1%} of the map above the top window (stacking off)")
        elif level > 0:
            log(f"  [windows] ({ix}, {iy}): {level + 1} stacked windows, floors {iz0} .. {iz} cells")
    return out


@dataclass
class Grid:
    lo: Tuple[int, int, int]  # lattice cell of the grid's lo corner
    shape: Tuple[int, int, int]  # cells

    @classmethod
    def around(cls, windows: Sequence[Window], r: int, other: Optional["Grid"] = None) -> "Grid":
        lo = np.min([[w.ix, w.iy, w.iz] for w in windows], 0)
        hi = np.max([[w.ix, w.iy, w.iz] for w in windows], 0) + r
        if other is not None:
            lo = np.minimum(lo, other.lo)
            hi = np.maximum(hi, np.asarray(other.lo) + other.shape)
        return cls(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo))

    def offset(self, w: Window) -> Tuple[int, int, int]:
        return (w.ix - self.lo[0], w.iy - self.lo[1], w.iz - self.lo[2])

    def place(self, other: "Grid") -> Tuple[slice, slice, slice]:
        """Slices of this grid that hold `other` (which must lie inside it)."""
        o = [a - b for a, b in zip(other.lo, self.lo)]
        assert all(v >= 0 for v in o) and all(a + s <= g for a, s, g in zip(o, other.shape, self.shape))
        return tuple(slice(a, a + s) for a, s in zip(o, other.shape))


def coverage_mask(grid: Grid, windows: Sequence[Window], r: int) -> torch.Tensor:
    """[GX, GY, GZ] bool: cells inside some window."""
    m = torch.zeros(grid.shape, dtype=torch.bool)
    for w in windows:
        ox, oy, oz = grid.offset(w)
        m[ox : ox + r, oy : oy + r, oz : oz + r] = True
    return m


def boundary_weight(r: int, width: int, device) -> torch.Tensor:
    """[r, r, r] float: 0 within `width` of the window's faces (x / y and z), else 1 (all 1 for width 0)."""
    wt = torch.ones(r, r, r, device=device)
    if width > 0:
        for d in range(3):
            idx = [slice(None)] * 3
            idx[d] = slice(0, width)
            wt[tuple(idx)] = 0
            idx[d] = slice(r - width, r)
            wt[tuple(idx)] = 0
    return wt


AGGREGATES = ("mean", "boundary", "central")


def _centrality(lc: torch.Tensor, size: int) -> torch.Tensor:
    """Squared distance of local cells / voxels [..., 3] (their centres) to the window centre: side-by-side
    windows split their overlap by x / y, stacked ones by z (Voronoi cells of the window centres)."""
    return (((lc.float() + 0.5) - size / 2) ** 2).sum(-1)


def dense_window_weights(offsets, r: int, shape, aggregate: str, boundary_width: int, device) -> List[torch.Tensor]:
    """
    Per window [r, r, r] weights of its velocity in the overlap average:
        mean      1 everywhere (GenRecon's dense SS aggregation)
        boundary  0 within boundary_width of the window's faces (x / y and z; falls back to the plain mean
                  where every covering window has weight 0, e.g. at the scene's border and floor)
        central   1 only for the window whose centre is nearest (Euclidean in 3D, so stacked windows split
                  their overlap in the middle; ties -> first window), i.e. no averaging: every cell takes one
                  window's velocity, all windows still see the overlap
    """
    assert aggregate in AGGREGATES, f"aggregate {aggregate!r} not in {AGGREGATES}"
    if aggregate == "mean":
        return [torch.ones(r, r, r, device=device)] * len(offsets)
    if aggregate == "boundary":
        return [boundary_weight(r, boundary_width, device)] * len(offsets)
    ar = torch.arange(r, device=device)
    d = _centrality(torch.stack(torch.meshgrid(ar, ar, ar, indexing="ij"), -1), r)
    best = torch.full(tuple(shape), float("inf"), device=device)
    owner = torch.full(tuple(shape), -1, dtype=torch.long, device=device)
    for i, (ox, oy, oz) in enumerate(offsets):
        q = (slice(ox, ox + r), slice(oy, oy + r), slice(oz, oz + r))
        upd = d < best[q]
        best[q] = torch.where(upd, d, best[q])
        owner[q] = torch.where(upd, torch.full_like(owner[q], i), owner[q])
    return [(owner[ox : ox + r, oy : oy + r, oz : oz + r] == i).float() for i, (ox, oy, oz) in enumerate(offsets)]


def sparse_window_weights(members, n: int, G: int, aggregate: str, boundary_width: int, device) -> List[torch.Tensor]:
    """As dense_window_weights for the SLAT voxels: members = [(indices into the n scene voxels, local coords)]."""
    assert aggregate in AGGREGATES, f"aggregate {aggregate!r} not in {AGGREGATES}"
    if aggregate == "mean":
        return [torch.ones(len(idx), device=device) for idx, _ in members]
    if aggregate == "boundary":
        wt3 = boundary_weight(G, boundary_width, device)
        return [wt3[lc[:, 0], lc[:, 1], lc[:, 2]] for _, lc in members]
    best = torch.full((n,), float("inf"), device=device)
    owner = torch.full((n,), -1, dtype=torch.long, device=device)
    for i, (idx, lc) in enumerate(members):
        d = _centrality(lc, G)
        upd = d < best[idx]
        best[idx[upd]] = d[upd]
        owner[idx[upd]] = i
    return [(owner[idx] == i).float() for i, (idx, _) in enumerate(members)]


def _known_reset(x, noise, known, t: float, sigma_min: float):
    """Inpainting constraint: known entries back on the forward path of their clean value at time t."""
    if known is None:
        return x
    x0, mask = known
    xt = (1 - t) * x0 + (sigma_min + (1 - sigma_min) * t) * noise
    return torch.where(mask, xt, x)


# ---------------------------------------------------------------------------------------------
# Stage 1: SS (dense latent cells)
# ---------------------------------------------------------------------------------------------


@torch.no_grad()
def multidiffusion_ss(
    model,
    sampler,
    layouts: torch.Tensor,
    offsets: Sequence[Tuple[int, int, int]],
    noise: torch.Tensor,
    params: dict,
    batch_size: int = 4,
    null_cond_tokens: int = 1029,
    null_cond_channels: int = 1024,
    aggregate: str = "mean",
    boundary_width: int = 0,
    known: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    amp_dtype=torch.bfloat16,
    log: Optional[Callable] = None,
) -> torch.Tensor:
    """
    MultiDiffusion of the layout-conditioned SS flow over windows of the scene latent.

    Args:
        sampler: the E1-2 sampler instance (FlowEulerGuidanceIntervalSampler); its _inference_model gives
                 each window's layout-CFG velocity exactly as sample_ss.
        layouts: [W, C_layout, r, r, r] model inputs of the windows to evaluate.
        offsets: their lo cells in the scene grid.
        noise:   [C, GX, GY, GZ] the scene's shared noise (on the device).
        params:  the sampler params (steps, rescale_t, guidance_strength, guidance_interval, guidance_rescale).
        aggregate / boundary_width: how overlapping windows' velocities are combined (dense_window_weights).
        known:   (x0 [C, GX, GY, GZ], mask [1, GX, GY, GZ] bool) of an extended scene, or None.
    Returns: the scene latent x0 [C, GX, GY, GZ] (cells no window covers keep their noise).
    """
    dev = noise.device
    r = getattr(model, "resolution", None) or layouts.shape[-1]  # latent window (the layout may be 64^3: S1v2 Arm 2)
    sig = sampler.sigma_min
    G = noise.shape[1:]
    wts = dense_window_weights(offsets, r, G, aggregate, boundary_width, dev)
    x = _known_reset(noise.clone(), noise, known, 1.0, sig)
    steps = flow_timesteps(params["steps"], params["rescale_t"])
    for k, (t, t_prev) in enumerate(steps):
        acc, acc_all = torch.zeros_like(x), torch.zeros_like(x)
        wsum, cnt = torch.zeros(G, device=dev), torch.zeros(G, device=dev)
        for s in range(0, len(offsets), batch_size):
            idx = list(range(s, min(s + batch_size, len(offsets))))
            sl = [(slice(None),) + tuple(slice(o, o + r) for o in offsets[i]) for i in idx]
            xb = torch.stack([x[q] for q in sl])
            B = len(idx)
            layout = layouts[idx].to(dev)
            null = torch.zeros(B, null_cond_tokens, null_cond_channels, device=dev)
            ones = torch.ones(B, device=dev)
            cond = {"cond_2D": null, "layout": layout, "layout_mask": ones}
            neg = {"cond_2D": null, "layout": layout, "layout_mask": ones * 0}
            with torch.autocast(device_type="cuda", dtype=amp_dtype):  # the model returns bf16; averaging and steps in fp32
                v = sampler._inference_model(
                    model, xb, t, cond, neg_cond=neg, guidance_strength=params["guidance_strength"],
                    guidance_interval=params["guidance_interval"], guidance_rescale=params.get("guidance_rescale", 0.0),
                ).float()
            for j, q in zip(idx, sl):
                acc[q] += v[j - s] * wts[j]
                acc_all[q] += v[j - s]
                wsum[q[1:]] += wts[j]
                cnt[q[1:]] += 1
        v_mean = torch.where(wsum > 0, acc / wsum.clamp(min=1e-8), acc_all / cnt.clamp(min=1))
        x = torch.where(cnt > 0, x - (t - t_prev) * v_mean, x)
        x = _known_reset(x, noise, known, t_prev, sig)
        if log is not None:
            log(f"  [SS] step {k + 1}/{len(steps)} t={t:.3f}")
    return x


@torch.no_grad()
def decode_ss_scene(dec, z: torch.Tensor, covered: torch.Tensor, tile: int = 48, halo: int = 16) -> torch.Tensor:
    """
    Joint SS decode of the scene latent [C, GX, GY, GZ] in x / y tiles of `tile` cells with a `halo`-cell
    context (the decoder's receptive field is ~12 cells: 9 convs at the latent level, 4 + 5 at 2x / 4x; cells
    outside every window are set to 0 first). -> occupancy logits [GX u, GY u, GZ u] float32 on the CPU,
    u = the decoder's upsampling (4). Equal to one pass over the whole latent (check_scene_gen.py S3).
    """
    C, GX, GY, GZ = z.shape
    z = torch.where(covered.to(z.device)[None], z, torch.zeros_like(z))
    out, u = None, None
    for x0 in range(0, GX, tile):
        for y0 in range(0, GY, tile):
            x1, y1 = min(x0 + tile, GX), min(y0 + tile, GY)
            a0, a1, b0, b1 = max(x0 - halo, 0), min(x1 + halo, GX), max(y0 - halo, 0), min(y1 + halo, GY)
            o = dec(z[None, :, a0:a1, b0:b1]).float()[0, 0]
            if u is None:
                u = o.shape[-1] // GZ
                out = torch.empty(GX * u, GY * u, GZ * u)
            out[x0 * u : x1 * u, y0 * u : y1 * u] = o[(x0 - a0) * u : (x1 - a0) * u, (y0 - b0) * u : (y1 - b0) * u].cpu()
    return out


@torch.no_grad()
def decode_ss_windows(dec, z: torch.Tensor, offsets, r: int, batch_size: int = 8) -> torch.Tensor:
    """Alternative: decode each window's latent alone (as in training) and average the logits where windows overlap."""
    C, GX, GY, GZ = z.shape
    acc = cnt = u = None
    for s in range(0, len(offsets), batch_size):
        part = offsets[s : s + batch_size]
        o = dec(torch.stack([z[:, ox : ox + r, oy : oy + r, oz : oz + r] for ox, oy, oz in part])).float()[:, 0].cpu()
        if acc is None:
            u = o.shape[-1] // r
            acc = torch.zeros(GX * u, GY * u, GZ * u)
            cnt = torch.zeros_like(acc)
        for (ox, oy, oz), lg in zip(part, o):
            q = tuple(slice(a * u, (a + r) * u) for a in (ox, oy, oz))
            acc[q] += lg
            cnt[q] += 1
    return torch.where(cnt > 0, acc / cnt.clamp(min=1), torch.full_like(acc, -1e4))


def occupancy_to_slat_coords(occ: torch.Tensor, pool: int) -> torch.Tensor:
    """[X, Y, Z] bool scene occupancy -> [N, 3] long SLAT voxels (pool x pool x pool max-pool), lexicographic order."""
    X, Y, Z = occ.shape
    return torch.argwhere(occ.reshape(X // pool, pool, Y // pool, pool, Z // pool, pool).any(5).any(3).any(1))


# ---------------------------------------------------------------------------------------------
# Segmented-SS condition (SLAT runs with condition.token_sources "seg"): voxel class rows on the scene occupancy
# ---------------------------------------------------------------------------------------------


def window_eps_id(w: "Window") -> int:
    """The P2 head's fixed-eps id of a window (trainers/ss_semantic_head.fixed_eps): its lattice cell, so a window
    re-noises the same way in every scene / extension that contains it."""
    import zlib

    return zlib.crc32(f"{w.ix},{w.iy},{w.iz}".encode()) & 0x7FFFFFFF


@torch.no_grad()
def seg_probs_p2(
    predictor,
    z: torch.Tensor,
    rows: torch.Tensor,
    n_rows: int,
    offsets: Sequence[Tuple[int, int, int]],
    layouts: Sequence[torch.Tensor],
    ids: Sequence[int],
    r: int,
    u: int,
    batch_size: int = 4,
    log: Optional[Callable] = None,
):
    """
    P2 head class probabilities of the occupied scene voxels, averaged over the windows that contain them (before
    any pooling to the SLAT token grid). Each window: the scene SS latent's window crop -> predictor.probs (re-noised
    with the window's fixed eps, as ss_semantic_infer / eval_ss_semantic --latents gen) -> softmax [C, (u r)^3] at the
    window's occupied scene voxels.

    Args:
        z: [C_ss, GX, GY, GZ] scene SS latent; rows: [X, Y, Z] int (CPU) row of each occupied scene voxel, -1 elsewhere
        (n_rows rows); offsets: window lo corners in cells; layouts: the head's layout input per window; ids: eps ids.
    Returns: (sum of the softmax [n_rows, C] float32, windows per row [n_rows] int32, head-gate mismatch per window
    [n_windows]: voxels where the head's own gate dec(z_window) > 0 differs from the scene occupancy).
    """
    dev = predictor.device
    acc, cnt, mismatch = None, torch.zeros(n_rows, dtype=torch.int32, device=dev), []
    R = u * r
    for b in range(0, len(offsets), batch_size):
        part = list(range(b, min(b + batch_size, len(offsets))))
        zb = torch.stack([z[:, o[0] : o[0] + r, o[1] : o[1] + r, o[2] : o[2] + r] for o in (offsets[i] for i in part)]).to(dev).float()
        p, occ_logits = predictor.probs(zb, torch.stack([layouts[i] for i in part]).to(dev), [ids[i] for i in part])
        if acc is None:
            acc = torch.zeros(n_rows, p.shape[1], dtype=torch.float32, device=dev)
        for j, i in enumerate(part):
            o = offsets[i]
            rw = rows[o[0] * u : o[0] * u + R, o[1] * u : o[1] * u + R, o[2] * u : o[2] * u + R].to(dev)
            m = rw >= 0
            acc.index_add_(0, rw[m].long(), p[j][:, m].T.float())
            cnt.index_add_(0, rw[m].long(), torch.ones(int(m.sum()), dtype=torch.int32, device=dev))
            mismatch.append(int(((occ_logits[j] > 0) != m).sum()))
        if log is not None and (b // batch_size) % 25 == 0:
            log(f"  [seg] P2 windows {part[-1] + 1}/{len(offsets)}")
    if acc is None:
        acc = torch.zeros(n_rows, 0, device=dev)
    return acc, cnt, mismatch


def seg_rows_from_gt(vox: np.ndarray, gt_coords: np.ndarray, gt_q: np.ndarray) -> np.ndarray:
    """Oracle rows [M, C] on the scene voxels vox [M, 3]: a GT voxel's own row, the nearest GT voxel's otherwise
    (as ss_semantic_infer.gt_labels_on, scene-wide)."""
    out = np.zeros((len(vox), gt_q.shape[1]), np.float32)
    if len(gt_coords) == 0 or len(vox) == 0:
        return out
    from scipy.spatial import cKDTree

    _, near = cKDTree(gt_coords).query(vox, k=1, workers=4)
    return gt_q[near].astype(np.float32)


def seg_token_features(vox: torch.Tensor, q: torch.Tensor, gcoords: torch.Tensor, pool: int, n_feats: int) -> torch.Tensor:
    """
    Per SLAT token features [N, n_feats] float32 (rows aligned with gcoords) from class rows q [M, C] (C = n_feats - 1)
    on the occupied scene voxels vox [M, 3]: channel 0 = share of the token's pool^3 voxels without class mass (empty
    or unlabelled), channels 1.. = sum of their rows / pool^3. The scene-grid occ_perturb.token_prob_features (and,
    for one-hot rows, token_label_features): pool 2 (32^3 tokens) = mean over the 8 voxels, pool 1 = the row.
    """
    assert q.shape[1] == n_feats - 1, f"{q.shape[1]} classes for {n_feats} feature channels"
    tok = vox.long() // pool
    S = torch.maximum(tok.max(0).values, gcoords.max(0).values).long() + 1
    key = lambda c: (c[:, 0].long() * S[1] + c[:, 1].long()) * S[2] + c[:, 2].long()
    gk = key(gcoords)
    order = torch.argsort(gk)
    tk = key(tok)
    pos = torch.searchsorted(gk[order], tk).clamp(max=len(gk) - 1)
    assert bool((gk[order][pos] == tk).all()), "occupied voxels outside the SLAT tokens"
    row = order[pos]
    w = 1.0 / pool**3
    out = torch.zeros(len(gcoords), n_feats, dtype=torch.float32, device=q.device)
    out[:, 1:].index_add_(0, row, q.float() * w)
    filled = torch.zeros(len(gcoords), dtype=torch.float32, device=q.device)
    filled.index_add_(0, row, (q.sum(1) > 0).float() * w)
    out[:, 0] = 1.0 - filled
    return out


def one_hot_rows(q: torch.Tensor) -> torch.Tensor:
    """Hard labels as rows: one-hot of the argmax where a row has class mass, all zero otherwise."""
    out = torch.zeros_like(q)
    has = q.sum(1) > 0
    out[has, q[has].argmax(1)] = 1.0
    return out


# ---------------------------------------------------------------------------------------------
# Stage 2: shape SLAT (sparse voxels)
# ---------------------------------------------------------------------------------------------


def _sparse_batch(locals_: Sequence[torch.Tensor], feats: torch.Tensor, C: int):
    from ..modules.sparse import SparseTensor

    dev = feats.device
    coords, layout, start = [], [], 0
    for j, lc in enumerate(locals_):
        n = lc.shape[0]
        coords.append(torch.cat([torch.full((n, 1), j, dtype=torch.int32, device=dev), lc.int()], -1))
        layout.append(slice(start, start + n))
        start += n
    x = SparseTensor(coords=torch.cat(coords), feats=feats)
    x._shape = torch.Size([len(locals_), C])
    x.register_spatial_cache("layout", layout)
    return x


def window_members(gcoords: torch.Tensor, offsets, G: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Per window: (indices into the scene voxels, local coords) of the voxels inside it."""
    out = []
    for off in offsets:
        o = torch.as_tensor(off, device=gcoords.device)
        inside = ((gcoords >= o) & (gcoords < o + G)).all(1)
        idx = torch.nonzero(inside)[:, 0]
        out.append((idx, gcoords[idx] - o))
    return out


@torch.no_grad()
def multidiffusion_slat(
    model,
    gcoords: torch.Tensor,
    offsets: Sequence[Tuple[int, int, int]],
    tokens: Sequence[Dict[str, torch.Tensor]],
    gspec: dict,
    sources: Sequence[str],
    noise: torch.Tensor,
    sampler: dict,
    G: int = 32,
    batch_size: int = 4,
    aggregate: str = "central",
    boundary_width: int = 1,
    known: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    sigma_min: float = 1e-5,
    log: Optional[Callable] = None,
    token_feats: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """
    MultiDiffusion of the E2 shape SLAT flow over the windows' voxels.

    Args:
        gcoords: [N, 3] scene SLAT voxels (in the scene grid, G / latent_res per cell: 2 at 32^3, 4 at 64^3), on the device.
        offsets: lo corners (SLAT voxels) of the windows to evaluate; tokens: their encoded conditions
                 ({source: [1, T, D]} each).
        noise:   [N, C] shared noise; known: (x0 [N, C], mask [N, 1] bool) or None.
        aggregate / boundary_width: overlap combination (sparse_window_weights; GenRecon: boundary, width 1;
                 default central, see the module docstring).
        sampler: steps, rescale_t, guidance_interval, guidance_rescale (the E2 eval sampler).
        token_feats: per-token condition inputs {token source: [N, D]} on the scene voxels (rows aligned with
                 gcoords, e.g. seg_token_features); each window batch gets its voxels' rows.
    Returns: normalised SLAT feats [N, C].
    """
    C = noise.shape[1]
    members = [(i, m) for i, m in enumerate(window_members(gcoords, offsets, G)) if len(m[0])]
    wts = sparse_window_weights([m for _, m in members], len(gcoords), G, aggregate, boundary_width, noise.device)
    x = _known_reset(noise.clone(), noise, known, 1.0, sigma_min)
    steps = flow_timesteps(sampler["steps"], sampler["rescale_t"])
    for k, (t, t_prev) in enumerate(steps):
        acc, acc_all = torch.zeros_like(x), torch.zeros_like(x)
        wsum, cnt = torch.zeros(len(x), device=x.device), torch.zeros(len(x), device=x.device)
        for s in range(0, len(members), batch_size):
            part = members[s : s + batch_size]
            idx = torch.cat([m[0] for _, m in part])
            xb = _sparse_batch([m[1] for _, m in part], x[idx], C)
            tok = {src: torch.cat([tokens[i][src] for i, _ in part]) for src in tokens[part[0][0]]}
            for src, f in (token_feats or {}).items():  # rows in the batch's token order (x[idx])
                tok[src] = f[idx]
            v = guided_velocity(
                model, xb, t, tok, gspec, sources, sampler["guidance_interval"], sampler["guidance_rescale"], sigma_min
            )
            w = torch.cat(wts[s : s + batch_size])
            acc.index_add_(0, idx, v * w[:, None])
            acc_all.index_add_(0, idx, v)
            wsum.index_add_(0, idx, w)
            cnt.index_add_(0, idx, torch.ones_like(w))
        v_mean = torch.where((wsum > 0)[:, None], acc / wsum.clamp(min=1e-8)[:, None], acc_all / cnt.clamp(min=1)[:, None])
        x = torch.where((cnt > 0)[:, None], x - (t - t_prev) * v_mean, x)
        x = _known_reset(x, noise, known, t_prev, sigma_min)
        if log is not None:
            log(f"  [SLAT] step {k + 1}/{len(steps)} t={t:.3f}")
    return x


def _is_oom(e: BaseException) -> bool:
    """torch's or cumesh's CUDA out-of-memory error."""
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e)


def _split_box(xyz: torch.Tensor, box: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The two halves (lo, hi) of box [2, 3], cut at the median of the voxels xyz inside it along its longest side."""
    side = box[1] - box[0]
    a = int(side.argmax())
    inside = xyz[((xyz >= box[0]) & (xyz < box[1])).all(1), a]
    cut = int(inside.median()) if len(inside) else int(box[0, a] + side[a] // 2)
    cut = min(max(cut, int(box[0, a]) + 1), int(box[1, a]) - 1)
    lo, hi = box.clone(), box.clone()
    lo[1, a], hi[0, a] = cut, cut
    return lo, hi


@torch.no_grad()
def kd_cells(xyz: torch.Tensor, max_voxels: int, overlap: int, min_side: int, max_cells: Optional[int] = None) -> List[torch.Tensor]:
    """
    Disjoint boxes [2, 3] (lo, hi exclusive) that tile the bounding box of the voxels xyz [N, 3]: split at the
    voxels' median along the longest side until a box padded by `overlap` (within the bounding box) holds at most
    max_voxels voxels and spans fewer than max_cells grid cells, or its longest side is min_side. Boxes whose padded
    region is empty are dropped.
    """
    scene = torch.stack([xyz.min(0).values, xyz.max(0).values + 1])

    def padded(box):
        return int(((xyz >= box[0] - overlap) & (xyz < box[1] + overlap)).all(1).sum())

    def cells(box):
        return int((torch.minimum(box[1] + overlap, scene[1]) - torch.maximum(box[0] - overlap, scene[0])).prod())

    out, todo = [], [scene]
    while todo:
        box = todo.pop()
        n = padded(box)
        side = box[1] - box[0]
        if (n <= max_voxels and (max_cells is None or cells(box) < max_cells)) or int(side.max()) <= min_side:
            if n:
                out.append(box)
            continue
        lo, hi = _split_box(xyz, box)
        todo += [hi, lo]
    return out


@torch.no_grad()
def decode_scene_mesh(
    dec, gcoords: torch.Tensor, feats: torch.Tensor, offsets, G: int, extent_m: float, max_voxels: Optional[int] = None,
    hole_perim_m: Optional[float] = None, overlap: int = 16, log: Callable = print,
):
    """
    Joint shape decode of the scene SLAT (feats NOT normalised) split into the windows, the chunked recipe of
    planopolis/pipelines/joint_decode.py (joint_decode_shape) sized for whole districts: the merged SLAT is cut into
    disjoint cells (kd_cells) of at most max_voxels voxels each incl. `overlap` SLAT voxels of context (None: one
    pass; a cell that runs out of GPU memory is split in two and retried, so max_voxels can fill the GPU); each
    cell's padded mesh is extracted on the GPU, hole-filled there up to
    layout_slat_utils.hole_perimeter(extent_m, hole_perim_m) (default 3% of a chunk's extent; 0 = the raw decoder
    mesh, as decode_meshes), cut to the faces whose centroid lies in the cell and parked on the CPU; the cells are
    merged on the CPU (boundary vertices by voxel). joint_decode_shape instead owns the bounding box of a group of
    windows, which overlap here (MultiDiffusion), so it kept the faces of the overlaps more than once (2.4x the
    faces on a 100 m scene), and it merges on the GPU (a 529-chunk HK sector: out of memory at 2.1e9 faces).
    -> (vertices [V, 3] float32, metres from the scene grid's lo corner, faces [F, 3] int64,
        groups [K + 1]: faces groups[k]:groups[k + 1] are group k's, a spatially compact tile, see display_mesh)
    """
    import cumesh
    import torch.nn.functional as F
    from o_voxel.convert import flexible_dual_grid_to_mesh

    from ..models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from ..modules.sparse import SparseTensor
    from ..pipelines.joint_decode import _filter_sparse_to_aabb, _merge_chunk_slats

    slats, rel = [], []
    for (idx, lc), off in zip(window_members(gcoords, offsets, G), offsets):
        if len(idx):
            coords = torch.cat([torch.zeros(len(idx), 1, dtype=torch.int32, device=gcoords.device), lc.int()], 1)
            slats.append(SparseTensor(feats=feats[idx], coords=coords))
            rel.append(torch.tensor(off, dtype=torch.float32) / G)
    if not slats:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), np.zeros(1, np.int64)
    R_in = dec.resolution // 2 ** (len(dec.num_blocks) - 1)
    joint, meta = _merge_chunk_slats(slats, rel, R_in)
    dev = joint.feats.device
    aabb = torch.stack([meta["mins"].float() / R_in - 0.5, meta["maxs"].float() / R_in - 0.5]).to(dev)  # chunk units
    up = dec.resolution // R_in
    grid_size = ((meta["maxs"] - meta["mins"]) * up).int()
    GY, GZ = int(grid_size[1]) + 1, int(grid_size[2]) + 1
    xyz = joint.coords[:, 1:].long()
    scene = torch.stack([xyz.min(0).values, xyz.max(0).values + 1])
    # o_voxel's flexible_dual_grid_to_mesh needs fewer than 2^32 cells in its grid: beyond, its 64-bit hashmap keys
    # connect wrong voxels (an HK sector, 9e10 cells: 2 % of the faces reach 86 m across), so each cell's mesh is
    # extracted in its own padded box, and cells are split until that box is below 2^32 fine voxels
    max_cells = (2**32 - 1) // up**3
    groups = kd_cells(xyz, max_voxels or len(xyz), overlap, R_in, max_cells)
    perim = hole_perimeter(extent_m, hole_perim_m) / extent_m
    vm = dec.voxel_margin
    def cell_mesh(own, n_new):
        part = joint if bool((own == scene).all()) else _filter_sparse_to_aabb(joint, own[0] - overlap, own[1] + overlap)
        h = SparseUnetVaeDecoder.forward(dec, part)
        vox = h.coords[:, 1:]
        box = torch.stack([torch.maximum(own[0] - overlap, scene[0]), torch.minimum(own[1] + overlap, scene[1])])
        v, f = flexible_dual_grid_to_mesh(
            vox - box[0].to(vox.dtype) * up, (1 + 2 * vm) * torch.sigmoid(h.feats[..., 0:3]) - vm, h.feats[..., 3:6] > 0,
            F.softplus(h.feats[..., 6:7]), aabb=aabb[0] + box / R_in, grid_size=((box[1] - box[0]) * up).int(), train=False,
        )
        n_dec, n_in = len(v), len(part.coords)
        del h, part
        if perim > 0 and len(f):  # on the cell's context-padded mesh: holes at the owned boundary are whole
            torch.cuda.empty_cache()  # cumesh allocates outside torch's cache
            m = cumesh.CuMesh()
            m.init(v.float(), f.int())
            m.fill_holes(max_hole_perimeter=float(perim))
            v, f = m.read()  # appends the new vertices and faces
            del m
        cen = v[f.long()].mean(1)
        keep = torch.ones(len(f), dtype=torch.bool, device=dev)
        for a in range(3):  # owned region; the scene's outer sides stay open
            if own[0, a] > scene[0, a]:
                keep &= cen[:, a] >= own[0, a] / R_in + aabb[0, a]
            if own[1, a] < scene[1, a]:
                keep &= cen[:, a] < own[1, a] / R_in + aabb[0, a]
        used, f = torch.unique(f[keep].long(), return_inverse=True)
        key = torch.empty(len(used), dtype=torch.long, device=dev)
        dv = used < n_dec  # decoder vertices: merged across cells by voxel; filled-hole vertices: own keys
        c = vox[used[dv]].long()
        key[dv] = (c[:, 0] * GY + c[:, 1]) * GZ + c[:, 2]
        n_add = int((~dv).sum())
        key[~dv] = -1 - n_new - torch.arange(n_add, device=dev)
        return ((v[used].float() + 0.5) * extent_m).cpu(), f.int().cpu(), key.cpu(), n_in, n_add

    vs, fs, ks, splits, n_new, k = [], [], [], [0], 0, 0
    cells = list(groups)
    while k < len(cells):
        try:
            out = cell_mesh(cells[k], n_new)
        except RuntimeError as e:  # a cell too large for the free GPU memory: split it and retry
            if not _is_oom(e) or int((cells[k][1] - cells[k][0]).max()) <= 1:
                raise
            out = None
        torch.cuda.empty_cache()
        if out is None:
            log(f"  [decode] cell {k + 1}: out of GPU memory, split in two")
            cells[k : k + 1] = list(_split_box(xyz, cells[k]))
            continue
        v, f, key, n_in, n_add = out
        n_new += n_add
        vs.append(v)
        fs.append(f)
        ks.append(key)
        splits.append(splits[-1] + len(f))
        if len(cells) > 1:
            log(f"  [decode] cell {k + 1}/{len(cells)}: {n_in:,} voxels ({(cells[k][1] - cells[k][0]).tolist()}) -> {len(v):,} vertices, {len(f):,} faces")
        k += 1
    _, inv = torch.unique(torch.cat(ks), return_inverse=True)
    del ks
    verts = torch.zeros(int(inv.max()) + 1, 3)
    verts[inv] = torch.cat(vs)
    faces = np.empty((splits[-1], 3), np.int64)
    off = 0
    for k, f in enumerate(fs):
        faces[splits[k] : splits[k + 1]] = inv[off + f.long()].numpy()
        off += len(vs[k])
    if len(cells) > 1:
        log(f"  [decode] merged: {len(verts):,} vertices (from {off:,}), {len(faces):,} faces")
    return verts.numpy(), faces, np.array(splits, np.int64)


def display_mesh(
    vertices: np.ndarray, faces: np.ndarray, groups: np.ndarray, target_faces: int, remesh_voxel_m: Optional[float] = None,
    max_faces: int = 40_000_000, log: Callable = print,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The exported / rendered copy of a decoded scene mesh: display remesh (layout_slat_utils.postprocess_mesh on a
    remesh_voxel_m grid; None: none) and decimation to ~target_faces (0: none), both cumesh passes on the GPU.
    A mesh over max_faces faces (more than one GPU pass holds) is processed in tiles of consecutive decode cells
    (`groups` from decode_scene_mesh) of up to max_faces / 4 faces (remeshed) or / 2: each tile is remeshed and
    decimated to its share of max(target_faces, max_faces / 2) faces, then the tiles together once more to
    target_faces. A tile (or the whole mesh) that runs out of GPU memory is split in two and retried.
    """
    if len(faces) <= max_faces:
        tiles, budget = [(0, len(faces))], target_faces
    else:
        budget = max(target_faces, max_faces // 2) if target_faces > 0 else 0
        # consecutive cells (kd_cells order: neighbours) per tile; the remesh's two-sided shell has 4-12x the faces
        # on HK high-rise blocks, so remeshed tiles take max_faces / 4 input faces (split again if that is too much)
        cap = max_faces // 4 if remesh_voxel_m else max_faces // 2
        bounds = [int(groups[0])]
        for a, b in zip(groups[1:-1], groups[2:]):
            if b - bounds[-1] > cap and a > bounds[-1]:
                bounds.append(int(a))
        bounds.append(int(groups[-1]))
        tiles = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    cuts = np.asarray(groups)

    def tile_mesh(a, b):
        used, f = np.unique(faces[a:b], return_inverse=True)
        v, f = vertices[used], f.reshape(-1, 3)
        torch.cuda.empty_cache()  # cumesh allocates outside torch's cache
        if remesh_voxel_m:
            v, f = postprocess_mesh(v, f, remesh_voxel_m)
            torch.cuda.empty_cache()
        n_re = len(f)
        if budget:
            v, f = simplify_mesh(v, f, max(1, round(budget * (b - a) / len(faces))))
        return np.asarray(v, np.float64), f, n_re

    vs, fs, n, k = [], [], 0, 0
    while k < len(tiles):
        a, b = tiles[k]
        try:
            out = tile_mesh(a, b)
        except RuntimeError as e:  # too large for the free GPU memory: split at the cell boundary nearest the middle
            if not _is_oom(e) or b - a < 2:
                raise
            out = None
        torch.cuda.empty_cache()
        if out is None:
            inner = cuts[(cuts > a) & (cuts < b)]
            m = int(inner[np.abs(inner - (a + b) / 2).argmin()]) if len(inner) else (a + b) // 2
            log(f"  [vis] tile {k + 1}: {b - a:,} faces out of GPU memory, split in two")
            tiles[k : k + 1] = [(a, m), (m, b)]
            continue
        v, f, n_re = out
        if len(tiles) > 1:
            log(f"  [vis] tile {k + 1}/{len(tiles)}: {b - a:,} faces{f' -> remeshed {n_re:,}' if remesh_voxel_m else ''} -> {len(f):,}")
        vs.append(v)
        fs.append(f + n)
        n += len(v)
        k += 1
    v, f = np.concatenate(vs), np.concatenate(fs)
    if len(tiles) == 1:
        if remesh_voxel_m:
            log(f"  [vis] remeshed: {len(faces)} -> {n_re} faces")
        return v, f
    log(f"  [vis] {len(faces):,} faces in {len(tiles)} tiles{' remeshed' if remesh_voxel_m else ''} -> {len(f):,} faces")
    if target_faces and len(f) <= max_faces:
        v, f = simplify_mesh(v, f, target_faces)
    return v, f


# ---------------------------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------------------------


def scene_face_colors(vertices: np.ndarray, faces: np.ndarray, mode: str, spec: LayoutSpec, canvas=None, origin=(0.0, 0.0, 0.0), z_range=None) -> np.ndarray:
    """
    [F, 3] in 0-1: "class" = palette colour of the canvas label under the face centroid (unknown: gray),
    "height" = viridis of the centroid z over z_range. vertices are metres from `origin` (scene frame).
    """
    from .layout_ss_utils import _VIRIDIS

    if len(faces) == 0:
        return np.zeros((0, 3), np.float32)
    cen = np.asarray(vertices, np.float64)[faces].mean(1) + np.asarray(origin)
    if mode == "class":
        lab = canvas.lookup(cen[:, :2])
        col = spec.palette[np.clip(lab, 0, None)].astype(np.float32) / 255.0
        col[lab < 0] = 0.6
        return col
    lo, hi = z_range if z_range is not None else (cen[:, 2].min(), cen[:, 2].max())
    t = np.clip((cen[:, 2] - lo) / max(hi - lo, 1e-6), 0, 1) * (len(_VIRIDIS) - 1)
    a = np.floor(t).astype(int)
    b = np.minimum(a + 1, len(_VIRIDIS) - 1)
    w = (t - a)[:, None]
    return ((_VIRIDIS[a] * (1 - w) + _VIRIDIS[b] * w) / 255.0).astype(np.float32)


def render_scene_views(vertices: np.ndarray, faces: np.ndarray, colors, bounds, r: float = 2.2, **kw) -> List[np.ndarray]:
    """
    mesh_views.render_mesh_views on a scene: the box bounds = (lo [3], hi [3]) (m) is scaled into the chunk
    cube: x / y centred, its longest side = the cube edge (x / y for flat scenes, z for tall stacked ones), its
    vertical middle at the cameras' target (the chunk views aim low), cameras a bit closer (r) than for a chunk.
    """
    from .mesh_views import render_mesh_views
    from .ss_voxel_render import LOOK_AT_Z

    lo, hi = np.asarray(bounds[0], np.float64), np.asarray(bounds[1], np.float64)
    S = float(max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6))
    v = np.asarray(vertices, np.float64) - lo
    v[:, 0] += (S - (hi[0] - lo[0])) / 2
    v[:, 1] += (S - (hi[1] - lo[1])) / 2
    v[:, 2] += S * (LOOK_AT_Z + 0.5) - (hi[2] - lo[2]) / 2
    return render_mesh_views(v, faces, S, colors, r=r, **kw)
