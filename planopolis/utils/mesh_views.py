"""
Multi-view mesh renders on the same cameras as the SS voxel renders (ss_voxel_render.DEFAULT_VIEWS: four
oblique corner views and a near-top-down view, north up), and voxel grids as surface meshes for export.
Used by the full layout -> mesh inference (infer_layout_full.py).

Meshes are in chunk metres (x east, y north, z up, [0, extent]^3), which map to TRELLIS's unit cube
[-0.5, 0.5]^3 like the voxel renders. Shading: flat, two-sided, lit by the voxel renders' world light
(ss_voxel_render.LIGHT_DIR) with the same ambient / diffuse split, so the same face direction has the same
brightness in mesh and voxel views.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .layout_ss_utils import _VIRIDIS, LayoutSpec
from .ss_voxel_render import BG, DEFAULT_VIEWS, LIGHT_DIR, _cameras

_RAST_CTX = {}
MAX_RAST_TRIS = 1 << 23  # triangles per nvdiffrast call (CUDA rasterizer: illegal memory access beyond 2^24)


def mesh_face_colors(
    vertices: np.ndarray, faces: np.ndarray, mode: str, spec: LayoutSpec, col_cls: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Colour per face [F, 3] in 0-1 (chunk metres), as ss_voxel_render.occupancy_colors:
        class:  colour of the input layout's class of the column (col_cls [R, R], [x, y]) under the face centroid
        height: viridis of the centroid height over the chunk
    """
    if len(faces) == 0:
        return np.zeros((0, 3), np.float32)
    cen = np.asarray(vertices, np.float64)[np.asarray(faces)].mean(1)
    if mode == "class":
        assert col_cls is not None, "class colours need col_cls [R, R]"
        R = col_cls.shape[0]
        ij = np.clip((cen[:, :2] / spec.extent_m * R).astype(np.int64), 0, R - 1)
        return spec.palette[col_cls[ij[:, 0], ij[:, 1]]].astype(np.float32) / 255.0
    if mode == "height":
        t = np.clip(cen[:, 2] / spec.extent_m, 0, 1) * (len(_VIRIDIS) - 1)
        lo = np.floor(t).astype(int)
        hi = np.minimum(lo + 1, len(_VIRIDIS) - 1)
        w = (t - lo)[:, None]
        return ((_VIRIDIS[lo] * (1 - w) + _VIRIDIS[hi] * w) / 255.0).astype(np.float32)
    raise ValueError(f"unknown colour mode {mode!r} (class | height)")


@torch.no_grad()
def render_mesh_views(
    vertices: np.ndarray,
    faces: np.ndarray,
    extent_m: float,
    face_colors: Optional[np.ndarray] = None,
    views: Sequence[Tuple[float, float]] = DEFAULT_VIEWS,
    resolution: int = 384,
    r: float = 2.7,
    fov: float = 35.0,
    ssaa: int = 2,
    device="cuda",
) -> List[np.ndarray]:
    """Mesh in chunk metres -> one [res, res, 3] uint8 per view (white background; gray without face_colors)."""
    import nvdiffrast.torch as dr

    from ..renderers.mesh_renderer import intrinsics_to_projection

    if len(faces) == 0:
        return [np.full((resolution, resolution, 3), BG, np.uint8) for _ in views]
    dev = torch.device(device)
    if dev not in _RAST_CTX:
        _RAST_CTX[dev] = dr.RasterizeCudaContext(device=dev)
    v = torch.as_tensor(np.asarray(vertices) / extent_m - 0.5, dtype=torch.float32, device=dev)
    f = torch.as_tensor(np.asarray(faces), dtype=torch.int32, device=dev).contiguous()
    tri = v[f.long()]
    n = F.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
    cen = tri.mean(1)
    col = (
        torch.full((len(faces), 3), 0.75, device=dev)
        if face_colors is None
        else torch.as_tensor(face_colors, dtype=torch.float32, device=dev)
    )
    light = F.normalize(torch.tensor(LIGHT_DIR, device=dev), dim=0)
    v_h = torch.cat([v, torch.ones_like(v[:, :1])], -1)
    S = resolution * ssaa
    imgs = []
    for orig, extr, intr in _cameras(views, r, fov, dev):
        clip = v_h @ (intrinsics_to_projection(intr, 0.1, 10.0) @ extr).T
        tid, depth = None, None  # [S, S], -1 = background; nearest over batches of faces
        for s0 in range(0, len(f), MAX_RAST_TRIS):
            rast, _ = dr.rasterize(_RAST_CTX[dev], clip[None].contiguous(), f[s0 : s0 + MAX_RAST_TRIS].contiguous(), (S, S))
            t = rast[0, ..., 3].long() - 1
            z = torch.where(t >= 0, rast[0, ..., 2], torch.full_like(rast[0, ..., 2], float("inf")))
            t = torch.where(t >= 0, t + s0, t)
            tid, depth = (t, z) if tid is None else (torch.where(z < depth, t, tid), torch.minimum(z, depth))
        n_cam = torch.where((((orig - cen) * n).sum(-1, keepdim=True) < 0), -n, n)  # two-sided: face the camera
        shade = col * (0.45 + 0.55 * (n_cam @ light).clamp(min=0))[:, None]
        img = torch.where((tid >= 0)[..., None], shade[tid.clamp(min=0)], torch.full_like(shade[:1], BG / 255.0))
        if ssaa > 1:
            img = F.avg_pool2d(img.permute(2, 0, 1)[None], ssaa)[0].permute(1, 2, 0)
        imgs.append((img.clamp(0, 1) * 255).round().byte().cpu().numpy())
    return imgs


def voxel_surface_mesh(occ: np.ndarray, voxel_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    [R, R, R] bool occupancy ([x, y, z]) -> the exposed cube faces as a triangle mesh in metres
    (vertices [V, 3], faces [F, 3], outward winding; shared corners merged).
    """
    occ = np.asarray(occ, bool)
    pad = np.pad(occ, 1)
    verts, tris, n = [], [], 0
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (1, -1):
            exposed = occ & ~np.roll(pad, -s, axis=a)[1:-1, 1:-1, 1:-1]  # neighbour in direction s is empty
            vox = np.argwhere(exposed)
            if not len(vox):
                continue
            base = vox.astype(np.float64)
            base[:, a] += s > 0
            quad = [(0, 0), (1, 0), (1, 1), (0, 1)]  # counter-clockwise around +e_a (e_b x e_c = e_a)
            if s < 0:
                quad = quad[::-1]
            corners = np.repeat(base[:, None], 4, 1)
            for k, (db, dc) in enumerate(quad):
                corners[:, k, b] += db
                corners[:, k, c] += dc
            verts.append(corners.reshape(-1, 3))
            idx = n + 4 * np.arange(len(vox))[:, None]
            tris += [idx + [0, 1, 2], idx + [0, 2, 3]]
            n += 4 * len(vox)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    v, inv = np.unique(np.concatenate(verts), axis=0, return_inverse=True)
    return v * voxel_m, inv.reshape(-1)[np.concatenate(tris)].astype(np.int64)
