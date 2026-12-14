"""
Per-frame Urban16 class ids and camera-Z depth of the generated mesh (768 x 432, horizontal FOV 90 deg, nvdiffrast).

Face classes come from mesh_seg.npz (face semantic decoder), mapped by name to the video model's Urban16 ids
(label set B: infrastructure -> bridge, barrier -> fence; unlabelled faces -> empty). A ray that hits nothing is sky
above the horizon and empty below. These are the rules of the paper's control renders.
"""
import json
import os

import numpy as np
import torch

from .common import EMPTY, FOV_X_DEG, HEIGHT, SKY, TO_URBAN16, WIDTH

MAX_RAST_TRIS = 1 << 23  # > 2^24 triangles per nvdiffrast call breaks the CUDA rasterizer
NEAR, FAR = 0.1, 1000.0


def read_ply(path):
    """Binary little-endian PLY, float x y z (+ other float vertex props), triangle faces 'list uchar int|uint'
    -> (V [N, 3] float32, F [M, 3] int32), read with np.fromfile; anything else goes through trimesh."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                break
            header.append(line.decode("ascii", "replace").strip())
            if header[-1] == "end_header":
                break
        offset = f.tell()
    elems, cur = [], None
    for line in header:
        tok = line.split()
        if tok[:1] == ["element"]:
            cur = {"name": tok[1], "n": int(tok[2]), "props": []}
            elems.append(cur)
        elif tok[:1] == ["property"] and cur is not None:
            cur["props"].append(tok[1:])
    fp = elems[1]["props"] if len(elems) == 2 else []
    if ("format binary_little_endian 1.0" in header and [e["name"] for e in elems] == ["vertex", "face"]
            and [q[-1] for q in elems[0]["props"][:3]] == ["x", "y", "z"] and all(q[0] in ("float", "float32") for q in elems[0]["props"])
            and len(fp) == 1 and fp[0][:2] == ["list", "uchar"] and fp[0][2] in ("int", "uint", "int32", "uint32")):
        nv, nf, npr = elems[0]["n"], elems[1]["n"], len(elems[0]["props"])
        V = np.fromfile(path, dtype="<f4", count=nv * npr, offset=offset).reshape(nv, npr)[:, :3]
        F = np.fromfile(path, dtype=np.dtype([("n", "u1"), ("i", "<i4", (3,))]), count=nf, offset=offset + nv * npr * 4)
        if len(F) == nf and (F["n"] == 3).all():
            return np.ascontiguousarray(V), np.ascontiguousarray(F["i"])
    import trimesh

    mesh = trimesh.load(path, process=False, force="mesh")
    return np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32)


def load_scene(scene, mesh="mesh_raw.ply"):
    """generate output folder -> (V, F, face class [M] (-1 = none), class names, class colours [C, 3] uint8, scene.json)."""
    V, Fc = read_ply(os.path.join(scene, mesh))
    z = np.load(os.path.join(scene, "mesh_seg.npz"))
    key = {"mesh_raw.ply": "mesh_raw_face_labels", "mesh.ply": "mesh_face_labels"}.get(mesh)
    if key is None or key not in z.files or len(z[key]) != len(Fc):
        raise ValueError(f"{scene}: mesh_seg.npz has no face classes for {mesh} (run infer.py with face semantics)")
    info = json.load(open(os.path.join(scene, "scene.json"))) if os.path.exists(os.path.join(scene, "scene.json")) else {}
    return V, Fc, z[key].astype(np.int64), [str(n) for n in z["class_names"]], np.asarray(z["class_colors"], np.uint8), info


def map_bounds(info, V):
    """The user's map (region and the input map, without the padding) in mesh metres -> (lo [2], hi [2])."""
    if not info:
        return V[:, :2].min(0).astype(np.float64), V[:, :2].max(0).astype(np.float64)
    st = info.get("settings", {})
    if st.get("mesh_y_up"):
        raise ValueError("the video step needs z-up meshes (run infer.py without --y_up)")
    origin = np.zeros(2) if st.get("world_coords") else np.asarray(info["grid"]["origin_m"][:2], np.float64)
    r, m = info["region_m"], info.get("map_bounds_m") or info["region_m"]
    lo = np.maximum([r[0], r[1]], [m[0], m[1]]) - origin
    hi = np.minimum([r[2], r[3]], [m[2], m[3]]) - origin
    return lo.astype(np.float64), hi.astype(np.float64)


def urban16_labels(lab, names):
    unknown = [n for n in names if n not in TO_URBAN16]
    if unknown:
        raise ValueError(f"face classes without a video-model class: {unknown}")
    lut = np.array([TO_URBAN16[n] for n in names], np.uint8)
    return np.where(lab >= 0, lut[np.clip(lab, 0, len(names) - 1)], EMPTY).astype(np.uint8), lut


def projection(fov_x, Wd, Ht, near, far):
    fx = 1.0 / np.tan(fov_x / 2)
    Pm = np.zeros((4, 4))
    Pm[0, 0], Pm[1, 1] = fx, fx * Wd / Ht
    Pm[2, 2], Pm[2, 3] = -(far + near) / (far - near), -2 * far * near / (far - near)
    Pm[3, 2] = -1
    return Pm


class ControlRenderer:
    """Mesh (cropped to the map) on the GPU; render(views) -> Urban16 ids [N, H, W] uint8, depth [N, H, W] float32."""

    def __init__(self, V, Fc, lab16, bounds=None, device="cuda", log=print):
        import nvdiffrast.torch as dr

        self.dr = dr
        n_all = len(Fc)
        if bounds is not None:  # faces whose centroid lies outside the map are left out (padding, overhangs)
            cen = V[Fc].mean(1)
            lo, hi = bounds
            keep = (cen[:, 0] >= lo[0]) & (cen[:, 0] <= hi[0]) & (cen[:, 1] >= lo[1]) & (cen[:, 1] <= hi[1])
            Fc, lab16 = Fc[keep], lab16[keep]
        self.n_faces = len(Fc)
        self.ctx = dr.RasterizeCudaContext(device=device)
        vt = torch.from_numpy(np.ascontiguousarray(V)).to(device)
        self.vh = torch.cat([vt, torch.ones_like(vt[:, :1])], 1)
        self.f = torch.from_numpy(np.ascontiguousarray(Fc)).int().to(device)
        self.flab = torch.cat([torch.zeros(1, dtype=torch.uint8, device=device), torch.from_numpy(lab16).to(device)])
        self.Pm = projection(np.deg2rad(FOV_X_DEG), WIDTH, HEIGHT, NEAR, FAR)
        self.fx = WIDTH / 2 / np.tan(np.deg2rad(FOV_X_DEG) / 2)
        u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
        self.dcam = np.stack([(u - WIDTH / 2) / self.fx, (v - HEIGHT / 2) / self.fx, np.ones_like(u)], -1)  # OpenCV rays
        self.device = device
        log(f"[controls] mesh: {n_all:,} faces, {self.n_faces:,} inside the map")

    def intrinsics(self):
        return dict(width=WIDTH, height=HEIGHT, fx=self.fx, fy=self.fx, cx=WIDTH / 2, cy=HEIGHT / 2, fov_x_deg=FOV_X_DEG)

    def _rasterize(self, views):
        dr = self.dr
        MVP = torch.tensor(self.Pm[None] @ views, dtype=torch.float32, device=self.device)
        MV = torch.tensor(views, dtype=torch.float32, device=self.device)
        clip = torch.einsum("bij,nj->bni", MVP, self.vh).contiguous()
        zcam = -torch.einsum("bij,nj->bni", MV, self.vh)[..., 2:3].contiguous()
        tid = depth = None
        for s0 in range(0, len(self.f), MAX_RAST_TRIS):
            fc = self.f[s0:s0 + MAX_RAST_TRIS].contiguous()
            rast, _ = dr.rasterize(self.ctx, clip, fc, (HEIGHT, WIDTH))
            t = rast[..., 3].long()
            d = dr.interpolate(zcam, rast, fc)[0][..., 0]
            d = torch.where(t > 0, d, torch.full_like(d, float("inf")))
            t = torch.where(t > 0, t + s0, t)
            if tid is None:
                tid, depth = t, d
            else:
                near = d < depth
                tid, depth = torch.where(near, t, tid), torch.where(near, d, depth)
        return tid.flip(1), depth.flip(1)  # nvdiffrast row 0 = bottom -> image row 0 = top

    def render(self, views, c2w_cv, batch=8):
        """views [N, 4, 4] world -> OpenGL camera; c2w_cv [N, 4, 4] OpenCV camera -> world (for the sky test)."""
        ids = np.zeros((len(views), HEIGHT, WIDTH), np.uint8)
        depth = np.zeros((len(views), HEIGHT, WIDTH), np.float32)
        for s in range(0, len(views), batch):
            tid, d = self._rasterize(views[s:s + batch])
            hit = tid > 0
            seg = self.flab[tid].cpu().numpy()
            d = torch.where(hit, d, torch.zeros_like(d)).cpu().numpy().astype(np.float32)
            hit = hit.cpu().numpy()
            for k in range(len(seg)):
                i = s + k
                up = (self.dcam @ c2w_cv[i, :3, :3].T)[..., 2] > 0  # the ray points above the horizon
                sg = seg[k].copy()
                sg[~hit[k]] = np.where(up[~hit[k]], SKY, EMPTY)
                ids[i], depth[i] = sg, d[k]
        return ids, depth
