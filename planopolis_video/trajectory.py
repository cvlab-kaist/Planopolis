"""
Camera paths through a generated scene mesh (metres, z up), cut into 81-frame clips for the video model.

Road route (the default):
  1. Drivable mask: a bird's-eye grid (bev_m, 0.5 m) of the near-horizontal faces (|n_z| > 0.7) whose face class is in
     path_classes (road, vehicle); morphological close / open; largest component. Too little road (< min_road_m2):
     ground too.
  2. Route: the longest geodesic path in the mask (two Dijkstra passes over the 8-connected grid, endpoints on the road
     centre), traced with a cost that prefers the road centre; or through waypoints "x,y;x,y;..." (mesh metres).
  3. Smoothed (Gaussian, smooth_m), ends within border_m of the map edge trimmed, resampled at speed / fps metres per
     frame; eye eye_m above the road surface; heading = route tangent (smoothed over heading_smooth_m), pitch fixed.
  The defaults follow the paper's street-level clips: 1.8 m eye, -5 deg pitch, ~7 m/s at 16 fps (~35 m per clip).

Camera file (instead of the road route): JSON or text, mesh metres, z up.
  JSON: a list of frames or {"frames": [...], optional "pitch_deg" (default for frames without one),
        "intrinsics": {"fov_x_deg"}, "c2w_convention": "opencv" | "opengl"}. Each frame: "eye": [x, y, z] and at most
        one of "look_at": [x, y, z] | "yaw_deg" (+ "pitch_deg"; yaw 0 = +x, 90 = +y, pitch < 0 = down) |
        "c2w" (4x4 camera-to-world, OpenCV axes unless "c2w_convention": "opengl"; also "c2w_opencv" / "c2w_opengl").
        Frames without an orientation look along the direction of travel with the default pitch.
  Text: one frame per row, "x y z" | "x y z yaw" | "x y z yaw pitch" | "x y z look_x look_y look_z" (deg, '#' comments).
  Every entry is one video frame (16 fps), unless keyframes=True: then the path is resampled at speed / fps and
  yaw / pitch interpolated between the keyframes.
A video clip is 81 frames (5 s at 16 fps). A longer path is cut into consecutive clips (clips="all") or its middle
clip(s) are kept (clips=N); a road route shorter than one clip is slowed down to fill it.
The trajectory.json this module writes is itself a valid camera file.
"""
import io
import json
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .common import FPS, FRAMES

GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV camera axes (x right, y down, z fwd) <-> OpenGL (y up, -z fwd)


@dataclass
class PathSettings:
    path_classes: str = "road,vehicle"
    waypoints: Optional[str] = None
    bev_m: float = 0.5
    min_road_m2: float = 400.0
    border_m: float = 15.0
    smooth_m: float = 4.0
    heading_smooth_m: float = 6.0
    speed: float = 7.0  # m/s
    fps: int = FPS
    eye_m: float = 1.8
    pitch: float = -5.0  # deg
    keyframes: bool = False  # camera file: entries are keyframes
    traj_smooth_m: float = 0.0  # keyframes: path smoothing sigma (m)


# ----------------------------------------------------------------------------------------------- road route


def bev_maps(V, Fc, lab, names, classes, res, lo=None, hi=None):
    """Drivable mask, its surface z, and a top-surface class map on a res-m grid over [lo, hi] (default: mesh xy)."""
    tri = V[Fc].astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    nz = np.abs(n[:, 2]) / np.maximum(2 * area, 1e-12)
    # area-weighted surface samples (about 4 per grid cell), so large flat triangles cover every cell they span
    k = np.clip(np.ceil(area / (0.25 * res * res)), 1, 256).astype(np.int64)
    fid = np.repeat(np.arange(len(Fc)), k)
    r1, r2 = np.random.default_rng(0).random((2, len(fid)))
    s1 = np.sqrt(r1)
    t = tri[fid]
    cen = (1 - s1)[:, None] * t[:, 0] + (s1 * (1 - r2))[:, None] * t[:, 1] + (s1 * r2)[:, None] * t[:, 2]
    lab, nz = lab[fid], nz[fid]
    lo = V[:, :2].min(0) if lo is None else np.asarray(lo, np.float64)
    hi = V[:, :2].max(0) if hi is None else np.asarray(hi, np.float64)
    W, H = (np.ceil((hi - lo) / res).astype(int) + 1)
    ij = ((cen[:, :2] - lo) / res).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
    cen, lab, nz, ij = cen[ok], lab[ok], nz[ok], ij[ok]
    flat = ij[:, 0] * H + ij[:, 1]
    order = np.lexsort((cen[:, 2], flat))  # top surface class: highest sample per cell
    last = np.r_[flat[order][1:] != flat[order][:-1], True]
    top = np.full(W * H, -1, np.int64)
    top[flat[order][last]] = lab[order][last]
    ids = [names.index(c) for c in classes if c in names]
    sel = np.isin(lab, ids) & (nz > 0.7)
    cnt = np.bincount(flat[sel], minlength=W * H)
    zsum = np.bincount(flat[sel], weights=cen[sel, 2], minlength=W * H)
    mask = (cnt > 0).reshape(W, H)
    zmap = np.where(cnt > 0, zsum / np.maximum(cnt, 1), np.nan).reshape(W, H)
    return mask, zmap, top.reshape(W, H), lo


def clean_mask(mask, res):
    k = max(1, int(round(1.0 / res)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, ker, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m.astype(bool)
    return cc == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def grid_graph(mask, weight):
    """8-connected graph over mask pixels; edge cost = step length * mean node weight."""
    W, H = mask.shape
    idx = -np.ones(mask.shape, np.int64)
    idx[mask] = np.arange(mask.sum())
    P = np.pad(idx, 1, constant_values=-1)
    Pw = np.pad(weight.astype(np.float64), 1)
    rows, cols, vals = [], [], []
    for di, dj in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        ib = P[1 + di:1 + di + W, 1 + dj:1 + dj + H]
        wb = Pw[1 + di:1 + di + W, 1 + dj:1 + dj + H]
        both = (idx >= 0) & (ib >= 0)
        rows.append(idx[both])
        cols.append(ib[both])
        vals.append(float(np.hypot(di, dj)) * 0.5 * (weight[both] + wb[both]))
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    N = int(mask.sum())
    return coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(N, N)).tocsr(), idx


def trace(pred, src, dst):
    path = [dst]
    while path[-1] != src:
        p = pred[path[-1]]
        if p < 0:
            raise RuntimeError("route endpoints are not connected")
        path.append(p)
    return path[::-1]


def plan_route(mask, res, waypoints_px=None, centre_k=4.0):
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) * res  # m to the road edge
    G_len, _ = grid_graph(mask, np.ones(mask.shape))
    G_ctr, _ = grid_graph(mask, 1.0 + centre_k / (dt + 0.5))
    pix = np.argwhere(mask)  # node id -> (i, j)
    if waypoints_px:
        nodes = [int(np.argmin(np.hypot(*(pix - p).T))) for p in waypoints_px]
    else:
        centre = dt[mask] >= min(2.0, 0.6 * dt.max())  # endpoints on the road centre, not on a curb
        d0 = dijkstra(G_len, indices=int(np.argmax(dt[mask])))
        d0 = np.where(centre & np.isfinite(d0), d0, -1)
        a = int(np.argmax(d0))
        da = dijkstra(G_len, indices=a)
        da = np.where(centre & np.isfinite(da), da, -1)
        nodes = [a, int(np.argmax(da))]
    route = []
    for s, t in zip(nodes[:-1], nodes[1:]):
        _, pred = dijkstra(G_ctr, indices=s, return_predecessors=True)
        seg = trace(pred, s, t)
        route += seg if not route else seg[1:]
    return pix[route].astype(np.float64), dt


def resample(P, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], 1)


def smooth(P, sigma):
    if sigma <= 0 or len(P) < 3:
        return P
    pad = int(3 * sigma) + 1
    Q = np.concatenate([np.repeat(P[:1], pad, 0), P, np.repeat(P[-1:], pad, 0)])  # hold the ends
    return ndimage.gaussian_filter1d(Q, sigma, axis=0)[pad:-pad]


def road_route(V, Fc, lab, names, a: PathSettings, bounds):
    """-> dense route points [N, 3] (0.25 m apart; z = road surface) and a top-down info dict.
    bounds: xy (lo, hi) of the map in mesh metres; the route stays inside and its ends keep border_m from the edge."""
    lo, hi = np.asarray(bounds[0], np.float64), np.asarray(bounds[1], np.float64)
    mask, zmap, top, lo = bev_maps(V, Fc, lab, names, a.path_classes.split(","), a.bev_m, lo, hi)
    raw = mask
    mask = clean_mask(raw, a.bev_m)
    used = a.path_classes
    if mask.sum() * a.bev_m ** 2 < a.min_road_m2:
        m2, z2, _, _ = bev_maps(V, Fc, lab, names, ["ground"], a.bev_m, lo, hi)
        mask, zmap, used = clean_mask(m2 | raw, a.bev_m), np.where(np.isnan(zmap), z2, zmap), used + ",ground"
    if mask.sum() < 4:
        raise RuntimeError("no drivable surface (road / ground) in the mesh: give a camera file instead")
    wp = None
    if a.waypoints:
        wp = [((np.array(list(map(float, w.split(",")))) - lo) / a.bev_m) for w in a.waypoints.split(";")]
    route_px, _ = plan_route(mask, a.bev_m, wp)
    xy = route_px * a.bev_m + lo
    xy = smooth(resample(xy, 0.25), a.smooth_m / 0.25)
    if a.border_m > 0 and not a.waypoints:  # route ends that hug the map edge would look out of the scene
        d = np.minimum(xy - lo, hi - xy).min(1)
        ok = np.flatnonzero(d >= a.border_m)
        if len(ok) and (ok[-1] - ok[0]) * 0.25 >= 30.0:
            xy = xy[ok[0]:ok[-1] + 1]
    known = ~np.isnan(zmap)  # road surface height: nearest known cell, smoothed along the route
    _, (ii, jj) = ndimage.distance_transform_edt(~known, return_indices=True)
    zfill = zmap[ii, jj]
    ij = np.clip(((xy - lo) / a.bev_m).astype(int), 0, np.array(mask.shape) - 1)
    zr = smooth(zfill[ij[:, 0], ij[:, 1]][:, None], 3.0 / 0.25)[:, 0]
    length = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    return np.c_[xy, zr], dict(mask=mask, top=top, lo=lo, used=used, length_m=length)


def path_heading(P, smooth_m):
    """Direction-of-travel yaw (rad) per point of an xy(z) path; standing still keeps the previous heading."""
    if len(P) < 2:
        return np.zeros(len(P))
    step = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)
    mean = float(step[step > 1e-9].mean()) if (step > 1e-9).any() else 1.0
    d = np.gradient(smooth(P[:, :2].astype(np.float64), max(1.0, smooth_m / mean)), axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    ok = np.linalg.norm(d, axis=1) > 1e-9
    if not ok.any():
        return np.zeros(len(P))
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(P)), -1))
    idx[idx < 0] = np.flatnonzero(ok)[0]
    return np.unwrap(yaw[idx])


# ----------------------------------------------------------------------------------------------- camera files


def look_angles(eye, target):
    d = np.asarray(target, np.float64) - np.asarray(eye, np.float64)
    if np.linalg.norm(d) < 1e-9:
        raise ValueError(f"look_at {list(target)} equals the eye")
    return float(np.arctan2(d[1], d[0])), float(np.arctan2(d[2], np.hypot(d[0], d[1])))


def read_camera_file(path):
    """-> (frames [{"eye", "yaw", "pitch", "c2w_gl"}, None = not given], meta)."""
    meta, frames = {}, []
    if str(path).lower().endswith(".json"):
        d = json.load(open(path))
        meta = d if isinstance(d, dict) else {}
        raw = d["frames"] if isinstance(d, dict) else d
        default_pitch = meta.get("pitch_deg")
        conv = "opengl" if str(meta.get("c2w_convention", "opencv")).lower().startswith("opengl") else "opencv"
        for k, fr in enumerate(raw):
            c2w = None
            for key, cv in (("c2w", conv), ("c2w_opencv", "opencv"), ("c2w_opengl", "opengl")):
                if key in fr:
                    c2w = np.asarray(fr[key], np.float64).reshape(4, 4)
                    c2w = c2w @ GL_FROM_CV if cv == "opencv" else c2w
                    break
            eye = fr.get("eye", fr.get("position"))
            if eye is None and c2w is None:
                raise ValueError(f"{path}: frame {k} has no eye")
            eye = np.asarray(eye if eye is not None else c2w[:3, 3], np.float64)
            f = dict(eye=eye, yaw=None, pitch=None, c2w_gl=None)
            if "look_at" in fr:
                f["yaw"], f["pitch"] = look_angles(eye, fr["look_at"])
            elif "yaw_deg" in fr:
                f["yaw"] = float(np.deg2rad(float(fr["yaw_deg"])))
                pd = fr.get("pitch_deg", default_pitch)
                f["pitch"] = None if pd is None else float(np.deg2rad(float(pd)))
            elif c2w is not None:
                c2w = c2w.copy()
                c2w[:3, 3] = eye
                f["c2w_gl"] = c2w
            frames.append(f)
    else:
        rows = np.loadtxt(io.StringIO(open(path).read().replace(",", " ")), comments="#", ndmin=2)
        for k, r in enumerate(rows):
            f = dict(eye=r[:3].astype(np.float64), yaw=None, pitch=None, c2w_gl=None)
            if len(r) in (4, 5):
                f["yaw"] = float(np.deg2rad(r[3]))
                f["pitch"] = float(np.deg2rad(r[4])) if len(r) == 5 else None
            elif len(r) == 6:
                f["yaw"], f["pitch"] = look_angles(r[:3], r[3:6])
            elif len(r) != 3:
                raise ValueError(f"{path}: row {k} has {len(r)} numbers (3, 4, 5 or 6 expected)")
            frames.append(f)
    if not frames:
        raise ValueError(f"{path}: no frames")
    return frames, meta


def look_view(eye, yaw, pitch):
    """World -> OpenGL camera (x right, y up, looking -z) at eye looking along (yaw, pitch), no roll, z-up world."""
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    u = np.cross(r, f)
    Vm = np.eye(4)
    Vm[0, :3], Vm[1, :3], Vm[2, :3] = r, u, -f
    Vm[:3, 3] = -Vm[:3, :3] @ eye
    return Vm


def file_cameras(path, a: PathSettings):
    """Camera file -> eye [N, 3], yaw [N], pitch [N] (rad), views [N, 4, 4] (world -> OpenGL camera), meta."""
    frames, meta = read_camera_file(path)
    eye = np.stack([f["eye"] for f in frames])
    has_mat = [f["c2w_gl"] is not None for f in frames]
    views = None
    if a.keyframes:
        if any(has_mat):
            raise ValueError("c2w frames cannot be keyframes: give yaw_deg / look_at, or drop keyframes")
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(eye, axis=0), axis=1))]
        if len(eye) < 2 or s[-1] <= 0:
            raise ValueError("keyframes need at least two different positions")
        t = np.r_[np.arange(0, s[-1], a.speed / a.fps), s[-1]]
        tang = path_heading(eye, 0.0)
        kyaw = np.unwrap([f["yaw"] if f["yaw"] is not None else tang[k] for k, f in enumerate(frames)])
        kpitch = np.array([f["pitch"] if f["pitch"] is not None else np.deg2rad(a.pitch) for f in frames])
        keep = np.r_[True, np.diff(s) > 0]
        eye = np.stack([np.interp(t, s[keep], eye[keep, k]) for k in range(3)], 1)
        if a.traj_smooth_m > 0:
            eye = smooth(eye, a.traj_smooth_m / (a.speed / a.fps))
        if all(f["yaw"] is None for f in frames):
            yaw = path_heading(eye, a.heading_smooth_m)
        else:
            yaw = np.interp(t, s[keep], kyaw[keep])
        pitch = np.interp(t, s[keep], kpitch[keep])
    elif all(has_mat):
        c2w = np.stack([f["c2w_gl"] for f in frames])
        views = np.linalg.inv(c2w)
        fwd = -c2w[:, :3, 2]
        yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
        pitch = np.arcsin(np.clip(fwd[:, 2], -1, 1))
    elif any(has_mat):
        raise ValueError("mix of c2w and yaw / look_at frames: give every frame the same kind")
    else:
        tang = path_heading(eye, a.heading_smooth_m)
        yaw = np.array([f["yaw"] if f["yaw"] is not None else tang[k] for k, f in enumerate(frames)])
        pitch = np.array([f["pitch"] if f["pitch"] is not None else np.deg2rad(a.pitch) for f in frames])
    if views is None:
        views = np.stack([look_view(e, y, pt) for e, y, pt in zip(eye, yaw, pitch)])
    return eye, np.asarray(yaw, np.float64), np.asarray(pitch, np.float64), views, meta


# ----------------------------------------------------------------------------------------------- clips


def route_cameras(route, a: PathSettings, clips):
    """Dense road route -> per-frame eye / yaw / pitch / views of the selected clips' frames (list per clip)."""
    length = float(np.sum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)))
    step = a.speed / a.fps
    if length < (FRAMES - 1) * step:  # shorter than one clip: slow down to fill it
        step = length / (FRAMES - 1)
    P = resample(route, step)
    if len(P) < FRAMES:
        P = np.concatenate([P, np.repeat(P[-1:], FRAMES - len(P), 0)])
    yaw = path_heading(P, a.heading_smooth_m)
    eye = P + np.array([0, 0, a.eye_m])
    pitch = np.full(len(eye), np.deg2rad(a.pitch))
    return split(eye, yaw, pitch, None, clips), step * a.fps


def split(eye, yaw, pitch, views, clips):
    """Consecutive 81-frame clips; clips = "all" or N (the middle N). Leftover frames at both ends are dropped."""
    n_all = len(eye) // FRAMES
    if n_all == 0:
        raise ValueError(f"the camera path has {len(eye)} frames; a clip needs {FRAMES} (use keyframes to resample)")
    n = n_all if clips == "all" else max(1, min(int(clips), n_all))
    start = (len(eye) - n * FRAMES) // 2
    if views is None:
        views = np.stack([look_view(e, y, pt) for e, y, pt in zip(eye, yaw, pitch)])
    out = []
    for k in range(n):
        s = slice(start + k * FRAMES, start + (k + 1) * FRAMES)
        out.append(dict(eye=eye[s], yaw=yaw[s], pitch=pitch[s], views=views[s], first_frame=s.start))
    return out


def save_topdown(info, clips, colors, path, res, full_path=None):
    """Top-surface classes, drivable mask (light), the whole path (grey) and each clip's path (red; start green)."""
    import imageio.v2 as imageio

    top = info["top"]
    img = np.where(top[..., None] >= 0, colors[np.clip(top, 0, len(colors) - 1)], 0).astype(np.uint8)
    img = (img * 0.55).astype(np.uint8)
    if info.get("mask") is not None:
        img[info["mask"]] = (0.5 * img[info["mask"]] + 0.5 * np.array([255, 255, 255])).astype(np.uint8)
    img = np.ascontiguousarray(np.transpose(img, (1, 0, 2))[::-1])  # rows = north up
    H = img.shape[0]
    scale = max(1, 800 // max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if full_path is not None and len(full_path) > 1:
        pts = (np.asarray(full_path)[:, :2] - info["lo"]) / res
        pl = (np.stack([pts[:, 0], H - 1 - pts[:, 1]], 1) * scale).astype(np.int32)
        cv2.polylines(img, [pl], False, (200, 200, 200), 1, cv2.LINE_AA)
    for k, c in enumerate(clips):
        pts = (c["eye"][:, :2] - info["lo"]) / res
        pl = (np.stack([pts[:, 0], H - 1 - pts[:, 1]], 1) * scale).astype(np.int32)
        cv2.polylines(img, [pl], False, (255, 40, 40), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(pl[0]), 6, (40, 255, 40), -1)
        cv2.putText(img, str(k), tuple(pl[0] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    imageio.imwrite(path, img)
