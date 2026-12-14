"""
E2 (uwm docs/experiments/E2_shape_slat_dino_cond.md): keep states, guidance specs, the multi-state SLAT
sampler, shape decoding and the surface metrics. Shared by the trainer, the evaluation script and the
checks.

Keep state
----------
A keep state is the set of condition sources that are kept, written as their names joined by "+" in
source order ("semantic+height", "semantic", "height"); the empty set is written "" in configs and
named "none" in logs. Training samples one state per sample from a categorical distribution
(cond_drop.probs); sampling evaluates the model at the states a guidance spec needs.

Guidance spec
-------------
A spec is a linear combination of velocities at keep states, sum_j coef_j * v(state_j), coefficients
summing to 1, plus a "positive" state (used outside the guidance interval and as the reference of the
CFG rescale, as TRELLIS.2's cond branch):
    joint             v0 + w (v_all - v0)
    single (source s) v0 + w (v_s - v0)
    chain  (order)    v0 + w_1 (v_S1 - v0) + w_2 (v_S12 - v_S1) + ...   (S1 = first source, S12 = first two, ...)
    none              v0
"""

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .layout_ss_utils import LayoutSpec, map_to_xy, subset_mask

# TRELLIS.2-4B pipeline.json "shape_slat_sampler"
DEFAULT_SLAT_SAMPLER = {
    "steps": 12,
    "guidance_strength": 7.5,
    "guidance_rescale": 0.5,
    "guidance_interval": [0.6, 1.0],
    "rescale_t": 3.0,
}
DEFAULT_PIPELINE_JSON = None  # release: planopolis.weights.Weights.slat_normalization
DEFAULT_SHAPE_DEC = None  # release: planopolis.weights.Weights.shape_decoder
HOLE_PERIM_FRAC = 0.03  # default largest filled hole: 3% of the chunk extent (TRELLIS.2 to_glb: 3e-2 of a unit asset)
SLAT_DOWNSAMPLE = 16  # shape VAE: O-Voxel resolution / token grid (512 -> 32^3, 1024 -> 64^3)
# shape decoder inference thresholds: a child voxel is kept if its subdivision logit > DEFAULT_SUBDIV_THRESH (TRELLIS.2: 0;
# -8 keeps thin / far-from-confident parts, the setting of every stage-2 scene since scenes_ood_v3), a dual-grid edge is
# crossed if its intersection logit > DEFAULT_INTERSECT_THRESH
DEFAULT_SUBDIV_THRESH = -8.0
DEFAULT_INTERSECT_THRESH = 0.0


def slat_resolution(cfg: dict) -> Tuple[int, int]:
    """
    (O-Voxel / decoder resolution, token grid) of an E2 config: dataset.args.resolution (512 | 1024: the store
    file shape_slat_<res>.npz and the shape decoder's set_resolution) and the flow model's resolution (32 | 64:
    its token grid, TRELLIS.2 slat_flow_img2shape_dit_1_3B_512 / _1024) must agree, res = 16 * grid.
    """
    res = int(cfg["dataset"]["args"].get("resolution", 512))
    grid = int(cfg["models"]["denoiser"]["args"]["resolution"])
    if res != SLAT_DOWNSAMPLE * grid:
        raise ValueError(f"config: dataset.args.resolution {res} != 16 x model resolution {grid} (512 / 32 or 1024 / 64)")
    return res, grid


# ---------------------------------------------------------------------------------------------
# Keep states
# ---------------------------------------------------------------------------------------------


def parse_state(s: str, sources: Sequence[str]) -> Tuple[str, ...]:
    """'semantic+height' -> ('semantic', 'height') in source order; '' / 'none' -> ()."""
    names = [] if s in ("", "none") else s.split("+")
    unknown = [n for n in names if n not in sources]
    assert not unknown, f"unknown sources {unknown} in keep state '{s}' (sources: {list(sources)})"
    return tuple(n for n in sources if n in names)


def state_name(state: Sequence[str]) -> str:
    return "+".join(state) if state else "none"


def keep_tensors(state: Sequence[str], sources: Sequence[str], B: int, device) -> Dict[str, torch.Tensor]:
    return {s: torch.full((B,), float(s in state), device=device) for s in sources}


class KeepSampler:
    """Categorical keep state per sample, probs {state string: p} (see the module docstring)."""

    def __init__(self, probs: Dict[str, float], sources: Sequence[str]):
        self.sources = list(sources)
        self.states = [parse_state(s, self.sources) for s in probs]
        assert len(set(self.states)) == len(self.states), "duplicate keep states in cond_drop.probs"
        p = np.array(list(probs.values()), dtype=np.float64)
        assert (p >= 0).all() and abs(p.sum() - 1) < 1e-6, f"cond_drop.probs must sum to 1, got {p.sum()}"
        self.probs = torch.tensor(p, dtype=torch.float64)
        self.names = [state_name(s) for s in self.states]

    def sample(self, B: int, device) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """-> keep {source: float [B]}, state index [B] (torch RNG, seeded per rank by the trainer)."""
        idx = torch.multinomial(self.probs, B, replacement=True)
        keep = {s: torch.tensor([float(s in self.states[i]) for i in idx.tolist()], device=device) for s in self.sources}
        return keep, idx


# ---------------------------------------------------------------------------------------------
# Guidance specs
# ---------------------------------------------------------------------------------------------


def guidance_spec(
    mode: str,
    sources: Sequence[str],
    w: float = 7.5,
    source: Optional[str] = None,
    order: Optional[Sequence[str]] = None,
    weights: Optional[Sequence[float]] = None,
) -> dict:
    """-> {"terms": [(state tuple, coef), ...], "positive": state tuple, "name": str}."""
    sources = list(sources)
    full, none = tuple(sources), ()
    if mode == "joint":
        terms, pos, name = [(full, w), (none, 1.0 - w)], full, "joint"
    elif mode == "single":
        assert source in sources, f"single guidance needs source in {sources}, got {source}"
        terms, pos, name = [((source,), w), (none, 1.0 - w)], (source,), f"single:{source}"
    elif mode == "chain":
        order = list(order or sources)
        assert sorted(order) == sorted(sources), f"chain order {order} must list every source once"
        ws = list(weights) if weights is not None else [w] * len(order)
        assert len(ws) == len(order)
        states = [parse_state("+".join(order[: j + 1]), sources) for j in range(len(order))]
        terms = [(none, 1.0 - ws[0])]
        for j, st in enumerate(states):
            terms.append((st, ws[j] - (ws[j + 1] if j + 1 < len(ws) else 0.0)))
        pos, name = states[-1], "chain:" + ">".join(order)
    elif mode == "none":
        terms, pos, name = [(none, 1.0)], none, "none"
    else:
        raise ValueError(f"unknown guidance mode '{mode}' (joint | single | chain | none)")
    merged: Dict[Tuple[str, ...], float] = {}
    for st, c in terms:
        merged[st] = merged.get(st, 0.0) + c
    return {"terms": [(st, c) for st, c in merged.items() if c != 0.0 or st == pos], "positive": pos, "name": name}


def guidance_spec_from_cfg(cfg: dict, sources: Sequence[str]) -> dict:
    """Config form: {"mode": ..., "w": ..., "source": ..., "order": [...], "weights": [...]} or
    {"terms": [{"keep": "semantic", "coef": 7.5}, ...], "positive": "semantic"}."""
    if "terms" in cfg:
        terms = [(parse_state(t["keep"], sources), float(t["coef"])) for t in cfg["terms"]]
        assert abs(sum(c for _, c in terms) - 1) < 1e-6, "guidance coefficients must sum to 1"
        pos = parse_state(cfg.get("positive", "+".join(sources)), sources)
        return {"terms": terms, "positive": pos, "name": cfg.get("name", "custom")}
    return guidance_spec(cfg.get("mode", "joint"), sources, cfg.get("w", 7.5), cfg.get("source"), cfg.get("order"), cfg.get("weights"))


# ---------------------------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------------------------


def _per_sample_std(x, feats: torch.Tensor) -> torch.Tensor:
    """Population std of each batch element's feats (all tokens and channels) -> [N, 1] broadcast."""
    out = torch.empty(feats.shape[0], 1, device=feats.device, dtype=feats.dtype)
    for sl in x.layout:
        f = feats[sl]
        out[sl] = (f.pow(2).mean() - f.mean().pow(2)).clamp(min=0).sqrt()
    return out


def flow_timesteps(steps: int, rescale_t: float) -> List[Tuple[float, float]]:
    """(t, t_prev) pairs from 1 to 0, as TRELLIS.2's FlowEulerSampler."""
    t_seq = np.linspace(1, 0, steps + 1)
    t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
    return list(zip(t_seq[:-1].tolist(), t_seq[1:].tolist()))


@torch.no_grad()
def guided_velocity(
    model,
    x,
    t: float,
    tokens: Dict[str, torch.Tensor],
    spec: dict,
    sources: Sequence[str],
    guidance_interval: Sequence[float] = (0.6, 1.0),
    guidance_rescale: float = 0.5,
    sigma_min: float = 1e-5,
    amp_dtype=torch.bfloat16,
) -> torch.Tensor:
    """
    The guided velocity feats [N, C] (float32) of a sparse SLAT batch x at time t under a guidance spec:
    one model pass per needed keep state, CFG rescale with the std per batch element.
    """
    B = x.shape[0]
    dev = x.feats.device

    def v_at(st):
        tt = torch.full((B,), 1000.0 * t, device=dev, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            return model(x, tt, {"tokens": tokens, "keep": keep_tensors(st, sources, B, dev)}).feats.float()

    guided = guidance_interval[0] <= t <= guidance_interval[1] and not (
        len(spec["terms"]) == 1 and spec["terms"][0][0] == spec["positive"]
    )
    if not guided:
        return v_at(spec["positive"])
    vs = {st: v_at(st) for st, _ in spec["terms"]}
    if spec["positive"] not in vs:
        vs[spec["positive"]] = v_at(spec["positive"])
    v = sum(c * vs[st] for st, c in spec["terms"])
    if guidance_rescale > 0:
        a, b = 1 - sigma_min, sigma_min + (1 - sigma_min) * t
        x0_pos = a * x.feats - b * vs[spec["positive"]]
        x0_cfg = a * x.feats - b * v
        x0_res = x0_cfg * (_per_sample_std(x, x0_pos) / _per_sample_std(x, x0_cfg).clamp(min=1e-8))
        x0 = guidance_rescale * x0_res + (1 - guidance_rescale) * x0_cfg
        v = (a * x.feats - x0) / b
    return v


@torch.no_grad()
def sample_slat(
    model,
    noise,
    tokens: Dict[str, torch.Tensor],
    spec: dict,
    sources: Sequence[str],
    steps: int = 12,
    rescale_t: float = 3.0,
    guidance_interval: Sequence[float] = (0.6, 1.0),
    guidance_rescale: float = 0.5,
    sigma_min: float = 1e-5,
    amp_dtype=torch.bfloat16,
    **_,
):
    """
    Euler sampling of a sparse SLAT (fixed coords = noise.coords) under a guidance spec. The tokens are
    encoded once by the caller; each needed keep state is one model pass with the same tokens.
    Matches TRELLIS.2's FlowEulerGuidanceIntervalSampler for the joint spec, with the CFG rescale std
    taken per batch element.
    """
    x = noise.replace(noise.feats.float())
    for t, t_prev in flow_timesteps(steps, rescale_t):
        v = guided_velocity(model, x, t, tokens, spec, sources, guidance_interval, guidance_rescale, sigma_min, amp_dtype)
        x = x.replace(x.feats - (t - t_prev) * v)
    return x


# ---------------------------------------------------------------------------------------------
# Normalisation and decoding
# ---------------------------------------------------------------------------------------------


def load_slat_normalization(cfg) -> Dict[str, torch.Tensor]:
    """{"mean", "std"} lists, or {"pipeline": pipeline.json, "key": "shape_slat_normalization"}, or None (default)."""
    cfg = cfg or {"pipeline": DEFAULT_PIPELINE_JSON}
    if "mean" not in cfg:
        cfg = json.load(open(cfg["pipeline"]))["args"][cfg.get("key", "shape_slat_normalization")]
    return {"mean": torch.tensor(cfg["mean"]).float(), "std": torch.tensor(cfg["std"]).float()}


def load_shape_decoder(
    path: str = DEFAULT_SHAPE_DEC,
    resolution: int = 512,
    device="cuda",
    subdiv_thresh: Optional[float] = None,
    intersect_thresh: Optional[float] = None,
):
    """Shape decoder for inference with its thresholds moved (None = DEFAULT_SUBDIV_THRESH / DEFAULT_INTERSECT_THRESH)."""
    from .. import models

    dec = models.from_pretrained(path).eval().to(device)
    dec.set_resolution(resolution)
    set_decoder_thresholds(
        dec,
        DEFAULT_SUBDIV_THRESH if subdiv_thresh is None else subdiv_thresh,
        DEFAULT_INTERSECT_THRESH if intersect_thresh is None else intersect_thresh,
    )
    return dec


@torch.no_grad()
def set_decoder_thresholds(dec, subdiv_thresh: float, intersect_thresh: float = 0.0) -> int:
    """
    Moves the decoder's hard decisions from logit > 0 to logit > t as a bias shift (logit - t > 0), in place:
    to_subdiv of every upsample block (subdivision) and output channels 3:6 (dual-grid edge intersection).
    Call once per loaded decoder (shifts add up). Returns the number of shifted upsample blocks.
    """
    n = 0
    for res in dec.blocks:
        for b in res:
            if getattr(b, "to_subdiv", None) is not None:
                b.to_subdiv.bias -= subdiv_thresh
                n += 1
    dec.output_layer.bias[3:6] -= intersect_thresh
    dec.subdiv_thresh, dec.intersect_thresh = float(subdiv_thresh), float(intersect_thresh)
    return n


def hole_perimeter(extent_m: float, hole_perim_m: Optional[float] = None) -> float:
    """Largest filled hole (m): hole_perim_m if given (0 = no filling), else HOLE_PERIM_FRAC of the chunk extent."""
    return HOLE_PERIM_FRAC * extent_m if hole_perim_m is None else float(hole_perim_m)


@torch.no_grad()
def fill_holes(vertices: np.ndarray, faces: np.ndarray, hole_perim_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Closes boundary loops up to hole_perim_m (m) of perimeter on the GPU (cumesh, as TRELLIS.2's to_glb); <= 0: no-op."""
    if hole_perim_m <= 0 or len(faces) == 0:
        return vertices, faces
    import cumesh

    m = cumesh.CuMesh()
    m.init(torch.as_tensor(vertices, dtype=torch.float32, device="cuda"), torch.as_tensor(faces, dtype=torch.int32, device="cuda"))
    m.fill_holes(max_hole_perimeter=float(hole_perim_m))
    v, f = m.read()
    return v.cpu().numpy().astype(np.asarray(vertices).dtype), f.cpu().numpy().astype(np.int64)


@torch.no_grad()
def decode_meshes(
    dec, slat_norm, norm: Dict[str, torch.Tensor], extent_m: float, hole_perim_m: Optional[float] = None
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Normalised SLAT batch -> [(vertices [V, 3] in chunk metres, faces [F, 3])] per batch element, holes filled
    up to hole_perimeter(extent_m, hole_perim_m) (default 3% of the extent; 0 = the raw decoder mesh).
    Every metric is computed on this mesh.
    """
    feats = slat_norm.feats.float() * norm["std"].to(slat_norm.device) + norm["mean"].to(slat_norm.device)
    meshes = dec(slat_norm.replace(feats))
    perim = hole_perimeter(extent_m, hole_perim_m)
    out = [(((m.vertices.float() + 0.5) * extent_m).cpu().numpy(), m.faces.cpu().numpy().astype(np.int64)) for m in meshes]
    return [fill_holes(v, f, perim) for v, f in out]


# ---------------------------------------------------------------------------------------------
# Mesh export
# ---------------------------------------------------------------------------------------------

MESH_FORMATS = ("obj", "ply", "glb")


def simplify_mesh(vertices: np.ndarray, faces: np.ndarray, target_faces: int) -> Tuple[np.ndarray, np.ndarray]:
    """Quadric decimation on the GPU (cumesh, as TRELLIS.2's Mesh.simplify) to ~target_faces; no-op if already below."""
    if target_faces <= 0 or len(faces) <= target_faces:
        return vertices, faces
    import cumesh

    m = cumesh.CuMesh()
    m.init(torch.as_tensor(vertices, dtype=torch.float32, device="cuda"), torch.as_tensor(faces, dtype=torch.int32, device="cuda"))
    m.simplify(int(target_faces), verbose=False)
    v, f = m.read()
    f = f.cpu().numpy().astype(np.int64)
    used, f = np.unique(f, return_inverse=True)  # drop the vertices decimation left unreferenced
    return v.cpu().numpy().astype(np.float64)[used], f.reshape(-1, 3)


# remesh_narrow_band_dc indexes its res^3 grid with 32-bit ints: beyond ~1290 voxels per side (126 m at 512 voxels per
# 50 m) it returns a corrupt mesh (vertices kilometres away, 20x the faces); larger meshes are remeshed in blocks
MAX_REMESH_RES = 1024


def _halving_friendly(n: int) -> int:
    """Smallest m >= n that halves down to <= 32 through even numbers only (remesh_narrow_band_dc's octree)."""

    def ok(x):
        while x > 32:
            if x % 2:
                return False
            x //= 2
        return True

    while not ok(n):
        n += 1
    return n


def postprocess_mesh(
    vertices: np.ndarray, faces: np.ndarray, voxel_m: float, hole_perim_m: float = 0.0, remesh: bool = True, band: float = 1.0,
    project_back: float = 0.9, _block: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Display-only cleanup of a decoded mesh on the GPU, the geometry steps of TRELLIS.2's o_voxel.to_glb(remesh=True):
    fill holes up to hole_perim_m (m) of perimeter (default 0: decode_meshes already filled them), then
    narrow-band UDF dual-contouring remesh on a voxel_m grid (the decoder's voxel), vertices projected back onto
    the decoded surface. Only for exported / rendered meshes: metrics are computed on the decoded (hole-filled) mesh.
    """
    if len(faces) == 0:
        return vertices, faces
    import cumesh

    m = cumesh.CuMesh()
    m.init(torch.as_tensor(vertices, dtype=torch.float32, device="cuda"), torch.as_tensor(faces, dtype=torch.int32, device="cuda"))
    if hole_perim_m > 0:
        m.fill_holes(max_hole_perimeter=float(hole_perim_m))
    v, f = m.read()
    if remesh:
        lo, hi = v.min(0).values, v.max(0).values
        res = _halving_friendly(max(int(np.ceil(float((hi - lo).max()) / voxel_m - 1e-3)), 1))
        if res > MAX_REMESH_RES and not _block:  # larger meshes (scenes): remeshed in blocks, whose shells meet at the cuts
            v, f = v.cpu().numpy().astype(np.float64), f.cpu().numpy().astype(np.int64)
            del m
            size = 0.9 * MAX_REMESH_RES * voxel_m
            lo = lo.cpu().numpy()
            nb = np.maximum(np.ceil((hi.cpu().numpy() - lo) / size), 1).astype(np.int64)
            cell = np.minimum(((v[f].mean(1) - lo) / size).astype(np.int64), nb - 1)
            bid = (cell[:, 0] * nb[1] + cell[:, 1]) * nb[2] + cell[:, 2]
            order = np.argsort(bid, kind="stable")
            bounds = np.searchsorted(bid[order], np.arange(int(nb.prod()) + 1))
            vs, fs, n = [], [], 0
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b == a:
                    continue
                used, fb = np.unique(f[order[a:b]], return_inverse=True)
                torch.cuda.empty_cache()
                bv, bf = postprocess_mesh(v[used], fb.reshape(-1, 3), voxel_m, 0.0, True, band, project_back, _block=True)
                vs.append(bv)
                fs.append(bf + n)
                n += len(bv)
            return np.concatenate(vs), np.concatenate(fs)
        v, f = cumesh.remeshing.remesh_narrow_band_dc(
            v, f, center=(lo + hi) / 2, scale=(res + 3 * band) * voxel_m, resolution=res, band=band, project_back=project_back, bvh=cumesh.cuBVH(v, f)
        )
    return v.cpu().numpy().astype(np.float64), f.cpu().numpy().astype(np.int64)


def save_mesh(path: str, vertices: np.ndarray, faces: np.ndarray, y_up: bool = False) -> None:
    """
    Writes a mesh in chunk metres (x east, y north, z up) by extension: .obj (text), .ply (binary) or .glb.
    y_up: rotate to y-up (x, z, -y) for viewers that assume it (glTF is y-up by spec, so .glb always is).
    """
    ext = path.rsplit(".", 1)[-1].lower()
    assert ext in MESH_FORMATS, f"unknown mesh format .{ext} ({' | '.join(MESH_FORMATS)})"
    v = np.asarray(vertices, np.float64)
    if y_up or ext == "glb":
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    f = np.asarray(faces, np.int64)
    if ext == "obj":
        with open(path, "w") as fh:
            fh.write(f"# {len(v)} vertices, {len(f)} faces; chunk metres, {'y' if y_up else 'z'} up\n")
            np.savetxt(fh, v, fmt="v %.4f %.4f %.4f")
            np.savetxt(fh, f + 1, fmt="f %d %d %d")
        return
    import trimesh

    trimesh.Trimesh(v, f, process=False).export(path)


# ---------------------------------------------------------------------------------------------
# Surface metrics
# ---------------------------------------------------------------------------------------------

HEIGHT_COLS = 128  # 0.3125 m columns for a 40 m chunk
MULTINOMIAL_MAX = 2**24  # torch.multinomial's limit on the number of categories
SURFACE_POINTS = 100_000
THRESHOLDS = (0.25, 0.5)


@torch.no_grad()
def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int = SURFACE_POINTS, seed: int = 0):
    """
    Area-uniform surface samples on the GPU (decoded meshes have ~1-2M faces at 32^3 tokens, ~4-20M at 64^3,
    where trimesh takes ~10 s+) -> points [n, 3], unit face normals [n, 3] (empty arrays for an empty mesh).
    Faces are drawn with torch.multinomial (not bitwise reproducible on the GPU: metrics move by ~1e-4 between
    runs) up to 2^24 faces, beyond by inverse-CDF sampling of the cumulated areas.
    """
    if len(faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    dev = torch.device("cuda")
    tri = torch.as_tensor(np.asarray(vertices), dtype=torch.float32, device=dev)[torch.as_tensor(np.asarray(faces), device=dev).long()]
    cr = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    area = cr.norm(dim=-1)
    if not (area > 0).any():
        return np.zeros((0, 3)), np.zeros((0, 3))
    g = torch.Generator(device=dev).manual_seed(seed)
    if len(area) <= MULTINOMIAL_MAX:
        fid = torch.multinomial(area, n, replacement=True, generator=g)
    else:  # torch.multinomial takes at most 2^24 categories: 64^3-token (1024) meshes can have more faces
        cdf = torch.cumsum(area.double(), 0)
        u = torch.rand(n, generator=g, device=dev, dtype=torch.float64) * cdf[-1]
        fid = torch.searchsorted(cdf, u).clamp_(max=len(area) - 1)
    r = torch.rand(n, 2, generator=g, device=dev)
    r = torch.where(r.sum(-1, keepdim=True) > 1, 1 - r, r)
    t = tri[fid]
    pts = t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0])
    nrm = cr[fid] / area[fid, None].clamp(min=1e-12)
    return pts.double().cpu().numpy(), nrm.double().cpu().numpy()


_RAST_CTX = {}
MAX_RAST_TRIS = 1 << 23  # triangles per nvdiffrast call (as mesh_views.py)


def top_height(vertices: np.ndarray, faces: np.ndarray, extent_m: float, cols: int = HEIGHT_COLS, ss: int = 4) -> np.ndarray:
    """
    Top-surface height (m) per column, [x, y] order [cols, cols]: orthographic top-down rasterisation
    (nvdiffrast) at cols * ss px, max over each column's ss x ss pixels; NaN where nothing is hit.
    """
    import nvdiffrast.torch as dr

    if len(faces) == 0:
        return np.full((cols, cols), np.nan, np.float32)
    dev = torch.device("cuda")
    if dev not in _RAST_CTX:
        _RAST_CTX[dev] = dr.RasterizeCudaContext(device=dev)
    v = torch.as_tensor(vertices, dtype=torch.float32, device=dev) / extent_m * 2 - 1
    pos = torch.stack([v[:, 0], v[:, 1], -0.5 * v[:, 2], torch.ones_like(v[:, 0])], -1)[None]
    tri_all = torch.as_tensor(faces, dtype=torch.int32, device=dev)
    vz = torch.as_tensor(vertices[:, 2:3], dtype=torch.float32, device=dev)[None].contiguous()
    R = cols * ss
    z = None
    # batches of faces: the CUDA rasterizer fails beyond 2^24 triangles (64^3-token meshes); one batch below 2^23
    for s0 in range(0, len(tri_all), MAX_RAST_TRIS):
        tri = tri_all[s0 : s0 + MAX_RAST_TRIS].contiguous()
        rast, _ = dr.rasterize(_RAST_CTX[dev], pos.contiguous(), tri, resolution=[R, R])
        zb, _ = dr.interpolate(vz, rast, tri)
        zb = torch.where(rast[0, ..., 3] > 0, zb[0, ..., 0], torch.full_like(zb[0, ..., 0], -torch.inf))  # [y, x]
        z = zb if z is None else torch.maximum(z, zb)
    h = torch.nn.functional.max_pool2d(z[None, None], ss)[0, 0].T  # [x, y]
    h = torch.where(torch.isfinite(h), h, torch.full_like(h, torch.nan))
    return h.cpu().numpy()


_MESH_RENDERER = {}


def render_oblique(vertices: np.ndarray, faces: np.ndarray, extent_m: float, size: int = 256, yaw_deg: float = -35.0, pitch_deg: float = 35.0) -> np.ndarray:
    """Oblique normal-map render of a chunk mesh (chunk metres), [size, size, 3] uint8. Meshes beyond MAX_RAST_TRIS
    faces (64^3 tokens) are decimated first (the CUDA rasterizer fails beyond 2^24 triangles)."""
    from ..renderers.mesh_renderer import MeshRenderer

    if len(faces) > MAX_RAST_TRIS:
        vertices, faces = simplify_mesh(vertices, faces, MAX_RAST_TRIS // 2)
    from ..representations.mesh.base import Mesh
    from .render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics

    if size not in _MESH_RENDERER:
        _MESH_RENDERER[size] = MeshRenderer({"resolution": size, "near": 0.1, "far": 10.0, "ssaa": 1})
    ext, intr = yaw_pitch_r_fov_to_extrinsics_intrinsics([np.deg2rad(yaw_deg)], [np.deg2rad(pitch_deg)], 2.2, 36)
    mesh = Mesh(
        torch.as_tensor(np.asarray(vertices) / extent_m - 0.5, dtype=torch.float32, device="cuda"),
        torch.as_tensor(np.asarray(faces), dtype=torch.int32, device="cuda"),
    )
    res = _MESH_RENDERER[size].render(mesh, ext[0], intr[0], return_types=["normal", "mask"])
    img = res["normal"].clamp(0, 1) * res["mask"][None] + (1 - res["mask"][None])
    return (img.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def column_classes(semantic: np.ndarray, n_labels: int, cols: int = HEIGHT_COLS) -> np.ndarray:
    """Majority label per column (ties -> lowest label; unknown pixels ignored; all unknown -> -1), [x, y]."""
    S = semantic.shape[0]
    assert S % cols == 0, f"map {S} px is not a multiple of {cols} columns"
    p = S // cols
    blocks = semantic.reshape(cols, p, cols, p).transpose(0, 2, 1, 3).reshape(cols, cols, p * p)
    counts = np.stack([(blocks == c).sum(-1) for c in range(n_labels)], -1)
    cls = np.where(counts.sum(-1) > 0, counts.argmax(-1), -1)
    return map_to_xy(cls)


def _column_of(pts: np.ndarray, extent_m: float, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    ij = np.clip((pts[:, :2] / extent_m * cols).astype(np.int64), 0, cols - 1)
    return ij[:, 0], ij[:, 1]


class Reference:
    """GT side of the metrics for one chunk, computed once: surface samples, normals, heights, classes."""

    def __init__(self, vertices, faces, semantic, spec: LayoutSpec, seed: int = 1):
        self.spec = spec
        self.pts, self.nrm = sample_surface(vertices, faces, seed=seed)
        self.height = top_height(vertices, faces, spec.extent_m)
        self.cls = column_classes(semantic, spec.n_labels)
        i, j = _column_of(self.pts, spec.extent_m, HEIGHT_COLS)
        self.pts_cls = self.cls[i, j]
        from scipy.spatial import cKDTree

        self.tree = cKDTree(self.pts)


def _surface_terms(d_pr, d_rp, n_pr, n_rp) -> Dict[str, float]:
    out = {}
    if len(d_pr) == 0 or len(d_rp) == 0:
        return {k: np.nan for k in ["chamfer", "accuracy", "completeness", "normal_consistency"] + [f"fscore@{t}" for t in THRESHOLDS]}
    out["accuracy"] = float(d_pr.mean())
    out["completeness"] = float(d_rp.mean())
    out["chamfer"] = (out["accuracy"] + out["completeness"]) / 2
    for t in THRESHOLDS:
        p, r = (d_pr < t).mean(), (d_rp < t).mean()
        out[f"fscore@{t}"] = float(2 * p * r / (p + r)) if p + r > 0 else 0.0
    out["normal_consistency"] = float((n_pr.mean() + n_rp.mean()) / 2)
    return out


def chunk_metrics(vertices: np.ndarray, faces: np.ndarray, ref: Reference, seed: int = 2) -> Dict[str, float]:
    """
    All metrics of one decoded chunk against its Reference (metres):
        chamfer (L1, mean of both directions), accuracy, completeness, fscore@0.25 / @0.5,
        normal_consistency (mean |n . n_nearest| of both directions), height_mae over columns with a
        surface in both, height_cover (GT columns that also have a predicted surface), and the same per
        class of the column (class/<name>/<metric>).
    """
    from scipy.spatial import cKDTree

    spec = ref.spec
    pts, nrm = sample_surface(vertices, faces, seed=seed)
    if len(pts) == 0:
        d_pr = n_pr = np.zeros(0)
        d_rp = np.full(len(ref.pts), np.inf)
        n_rp = np.zeros(len(ref.pts))
        cls_p = np.zeros(0, np.int64)
    else:
        d_pr, i_pr = ref.tree.query(pts, workers=8)
        d_rp, i_rp = cKDTree(pts).query(ref.pts, workers=8)
        n_pr = np.abs((nrm * ref.nrm[i_pr]).sum(-1))
        n_rp = np.abs((ref.nrm * nrm[i_rp]).sum(-1))
        i, j = _column_of(pts, spec.extent_m, HEIGHT_COLS)
        cls_p = ref.cls[i, j]
    out = _surface_terms(d_pr, d_rp, n_pr, n_rp)

    h = top_height(vertices, faces, spec.extent_m)
    gt_has, both = np.isfinite(ref.height), np.isfinite(ref.height) & np.isfinite(h)
    out["height_mae"] = float(np.abs(h - ref.height)[both].mean()) if both.any() else np.nan
    out["height_cover"] = float(both.sum() / max(gt_has.sum(), 1))

    for c, name in enumerate(spec.label_names):
        mp, mr = cls_p == c, ref.pts_cls == c
        if not mr.any():
            continue
        terms = _surface_terms(d_pr[mp], d_rp[mr], n_pr[mp], n_rp[mr])
        col = both & (ref.cls == c)
        terms["height_mae"] = float(np.abs(h - ref.height)[col].mean()) if col.any() else np.nan
        for k, v in terms.items():
            out[f"class/{name}/{k}"] = v
    return out


def aggregate_metrics(per_chunk: List[Dict[str, float]], tags: Sequence[Sequence[str]], subsets: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    """Mean over chunks (NaN-aware; a class metric over the chunks that contain the class), per report subset."""
    keys = sorted({k for m in per_chunk for k in m})
    out = {}
    for name, expr in {"all": None, **subsets}.items():
        mask = np.ones(len(per_chunk), bool) if expr is None else subset_mask(tags, expr)
        if not mask.any():
            continue
        sel = [m for m, keep in zip(per_chunk, mask) if keep]
        res = {"n_chunks": float(len(sel))}
        for k in keys:
            vals = np.array([m.get(k, np.nan) for m in sel], dtype=np.float64)
            res[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        out[name] = res
    return out


def bootstrap_ci(values: np.ndarray, n: int = 1000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean over chunks (NaNs dropped)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    rng = np.random.RandomState(seed)
    means = v[rng.randint(0, len(v), size=(n, len(v)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
