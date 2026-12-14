"""
Multi-view renders of SS occupancy grids (E1-2 inference, eval_layout_ss.py --render).

The voxels are rasterised with o_voxel's VoxelRenderer (flat colour per voxel, depth = distance along the
ray). Shading is added afterwards from the depth: the world-space surface normal of every pixel is
estimated from the back-projected depth and snapped to the nearest axis (every face of an
axis-aligned cube is), then lit by a fixed world light, so the same face direction has the same
brightness in every view. Face and silhouette edges are darkened so single voxels stay readable.

Conventions as in layout_ss_utils: occupancy [x, y, z] (z up) of the chunk cube, which maps to TRELLIS's
unit cube [-0.5, 0.5]^3.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .layout_ss_utils import _VIRIDIS, PC_COLORS, LayoutSpec

# (yaw, pitch) in degrees, camera at (sin yaw cos pitch, cos yaw cos pitch, sin pitch) * r from (0, 0, LOOK_AT_Z), looking at it:
# four oblique views from the corners, then a near-top-down view from the south, i.e. north up / east right
# like the 2D maps (grid.png)
DEFAULT_VIEWS: Tuple[Tuple[float, float], ...] = ((45, 30), (135, 30), (225, 30), (315, 30), (180, 89))
LIGHT_DIR = (0.35, 0.55, 1.0)  # world, z up: tops brightest, the four side directions all differ
BG = 255
LOOK_AT_Z = -0.2  # city chunks fill the lower part of the cube


def occupancy_colors(
    occ: np.ndarray, mode: str, spec: LayoutSpec, col_cls: Optional[np.ndarray] = None, gt: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    [R, R, R] bool -> (coords [N, 3] int, colours [N, 3] float 0-1).
        class:  colour of the input layout's majority class of the voxel's column (col_cls [R, R])
        height: viridis of the voxel's height over the chunk
        diff:   against gt: gray = both, red = pred only (extra), blue = GT only (missed); renders occ | gt
    """
    R = occ.shape[0]
    if mode == "diff":
        assert gt is not None
        parts = [(occ & gt, "correct"), (occ & ~gt, "extra"), (~occ & gt, "missed")]
        coords = np.concatenate([np.argwhere(m) for m, _ in parts], 0)
        colors = np.concatenate(
            [np.broadcast_to(np.asarray(PC_COLORS[k], np.float32), (int(m.sum()), 3)) for m, k in parts], 0
        )
        return coords, colors / 255.0
    coords = np.argwhere(occ)
    if mode == "class":
        assert col_cls is not None and col_cls.shape == (R, R), "class colours need col_cls [R, R]"
        colors = spec.palette[col_cls[coords[:, 0], coords[:, 1]]].astype(np.float32)
    elif mode == "height":
        t = (coords[:, 2] + 0.5) / R * (len(_VIRIDIS) - 1)
        lo = np.floor(t).astype(int)
        hi = np.minimum(lo + 1, len(_VIRIDIS) - 1)
        w = (t - lo)[:, None]
        colors = _VIRIDIS[lo] * (1 - w) + _VIRIDIS[hi] * w
    else:
        raise ValueError(f"unknown colour mode {mode!r} (class | height | diff)")
    return coords, colors.astype(np.float32) / 255.0


def _cameras(views: Sequence[Tuple[float, float]], r: float, fov: float, device):
    import utils3d

    out = []
    for yaw, pitch in views:
        yaw, pitch = np.deg2rad(yaw), np.deg2rad(pitch)
        target = torch.tensor([0.0, 0.0, LOOK_AT_Z], device=device)
        orig = target + torch.tensor(
            [np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)], dtype=torch.float32, device=device
        ) * r
        extr = utils3d.torch.extrinsics_look_at(orig, target, torch.tensor([0.0, 0.0, 1.0], device=device))
        f = torch.deg2rad(torch.tensor(float(fov), device=device))
        out.append((orig, extr, utils3d.torch.intrinsics_from_fov_xy(f, f)))
    return out


def _shade(color, depth, alpha, orig, extr, intr, voxel_size, step=4):
    """color [3, H, W], depth / alpha [H, W] -> shaded [3, H, W] in 0-1 on a white background."""
    H, W = depth.shape
    dev = depth.device
    # the rasteriser leaves isolated depth spikes at voxel corners (one-pixel cracks between neighbours):
    # 5x5 median over the hit pixels
    d = torch.where(alpha > 0.5, depth, torch.full_like(depth, float("nan")))
    win = F.unfold(d[None, None], 5, padding=2)[0]  # [25, H * W]
    med = win.nanmedian(0).values.view(H, W)
    depth = torch.where(alpha > 0.5, med, depth)
    v, u = torch.meshgrid(
        (torch.arange(H, device=dev) + 0.5) / H, (torch.arange(W, device=dev) + 0.5) / W, indexing="ij"
    )
    d_cam = torch.stack([(u - intr[0, 2]) / intr[0, 0], (v - intr[1, 2]) / intr[1, 1], torch.ones_like(u)], -1)
    d_world = F.normalize(d_cam @ extr[:3, :3], dim=-1)  # R^T d (row vectors)
    P = orig + depth[..., None] * d_world  # [H, W, 3]
    hit = alpha > 0.5

    def one_sided(dim, k=step):
        # the smaller of the forward / backward differences over k px (the rasterised depth is noisy at the
        # one-pixel scale), so the gradient does not cross an edge
        fwd = torch.roll(P, -k, dim) - P
        bwd = P - torch.roll(P, k, dim)
        return torch.where((fwd.norm(dim=-1) < bwd.norm(dim=-1))[..., None], fwd, bwd)

    n = torch.cross(one_sided(1), one_sided(0), dim=-1)
    n = torch.where(((n * d_world).sum(-1) > 0)[..., None], -n, n)  # face the camera
    axis = n.abs().argmax(-1)
    n_snap = F.one_hot(axis, 3).float() * torch.sign(torch.gather(n, -1, axis[..., None]))
    light = F.normalize(torch.tensor(LIGHT_DIR, device=dev), dim=0)
    lum = 0.45 + 0.55 * (n_snap @ light).clamp(min=0)
    out = color * lum[None]

    # edges: normal direction changes, or a depth jump of more than half a voxel, or the silhouette
    code = (axis * 2 + (torch.gather(n, -1, axis[..., None])[..., 0] > 0).long()).masked_fill(~hit, -1)
    edge = torch.zeros_like(hit)
    for dim in (0, 1):
        nb_code = torch.roll(code, 1, dim)
        nb_depth = torch.roll(depth, 1, dim)
        e = (code != nb_code) | (hit & (torch.roll(hit, 1, dim)) & ((depth - nb_depth).abs() > 0.5 * voxel_size))
        edge |= e | torch.roll(e, -1, dim)
    out = torch.where(edge[None] & (hit | torch.roll(hit, 1, 0) | torch.roll(hit, 1, 1))[None], out * 0.55, out)
    return torch.where(hit[None], out, torch.full_like(out, BG / 255.0))


@torch.no_grad()
def render_occupancy(
    coords: np.ndarray,
    colors: np.ndarray,
    res_grid: int,
    views: Sequence[Tuple[float, float]] = DEFAULT_VIEWS,
    resolution: int = 384,
    r: float = 2.7,
    fov: float = 35.0,
    ssaa: int = 2,
    device="cuda",
) -> List[np.ndarray]:
    """Voxels (coords [N, 3] on an res_grid^3 grid, colours [N, 3] 0-1) -> one [res, res, 3] uint8 per view."""
    from o_voxel.rasterize import VoxelRenderer

    if len(coords) == 0:
        return [np.full((resolution, resolution, 3), BG, np.uint8) for _ in views]
    vs = 1.0 / res_grid
    pos = (torch.as_tensor(coords, dtype=torch.float32, device=device) + 0.5) * vs - 0.5
    attrs = torch.as_tensor(colors, dtype=torch.float32, device=device)
    # ssaa is done here (render large, shade, then downsample): the renderer's own ssaa blurs the depth
    renderer = VoxelRenderer({"resolution": resolution * ssaa, "near": 0.1, "far": 10.0, "ssaa": 1})
    imgs = []
    for orig, extr, intr in _cameras(views, r, fov, device):
        ret = renderer.render(pos, attrs, vs, extr, intr)
        img = _shade(ret.attr[:3], ret.depth, ret.alpha, orig, extr, intr, vs, step=2 * ssaa)
        if ssaa > 1:
            img = F.avg_pool2d(img[None], ssaa)[0]
        imgs.append((img.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy())
    return imgs


def label_strip(text: str, height: int, width: int = 150) -> np.ndarray:
    """White [height, width, 3] tile with the text, for row titles of a render sheet."""
    per_line = max(1, (width - 12) // 6)  # PIL's default bitmap font is ~6 px per character
    lines = [text[k : k + per_line] for k in range(0, len(text), per_line)][:8]
    img = Image.new("RGB", (width, height), (255, 255, 255))
    ImageDraw.Draw(img).multiline_text((6, height // 2 - 6 * len(lines)), "\n".join(lines), fill=(0, 0, 0), spacing=2)
    return np.asarray(img)


def render_sheet(rows: Sequence[Tuple[str, List[np.ndarray]]], pad: int = 3) -> np.ndarray:
    """[(title, [view images])] -> one image: a row per method, a column per view."""
    out = []
    for title, imgs in rows:
        h = imgs[0].shape[0]
        sep = np.full((h, pad, 3), 255, np.uint8)
        tiles = [label_strip(title, h)] + sum([[sep, im] for im in imgs], [])
        out.append(np.concatenate(tiles, 1))
        out.append(np.full((pad, out[-1].shape[1], 3), 255, np.uint8))
    return np.concatenate(out[:-1], 0)
