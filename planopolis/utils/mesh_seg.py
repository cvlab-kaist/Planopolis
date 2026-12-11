"""
Stage-2 mesh segmentation of generated scenes: per-face semantic labels for the decoded scene mesh.

The model is jinhk's surface-query semantic decoder (TRELLIS.2 fork:
trellis2/models/sc_vaes/query_segmentation.py, trained by experiments/mesh_segmentation/train_queries.py on
mix3_v1_ss with our shape_slat_512.npz latents). Its inference parts are vendored here (forward passes and
weights layout unchanged, so its checkpoints load with strict=True):

    backbone     the TRELLIS.2 shape decoder trunk (SparseUnetVaeDecoder, pred_subdiv off) that upsamples the
                 32^3 shape SLAT to 512^3 along a GIVEN voxel hierarchy (guide_upsample_maps) instead of
                 predicting its subdivision; final features -> 64 channels
    conditioner  a 64^3 voxel class-probability volume [1, 14, 64, 64, 64] (channel 0 = empty), embedded and
                 added to every decoder stage (zero-initialised projections)
    classifier   queried at surface points: trilinear sample of the 512^3 sparse features + position + |normal|
                 -> 19 source logits, grouped (logsumexp) into the 14 merged classes of the label adapter

Training used GT support (the GT mesh voxelised at 512^3, o_voxel mesh_to_flexible_dual_grid) and GT 64^3
area-fraction conditions. For a generated scene (segment_scene):
    support      each window's crop of the decoded scene mesh, voxelised the same way in window coordinates;
                 fine voxels whose 32^3 parent is not a SLAT token of the window are dropped (support_hierarchy)
    latent       the window's tokens of the scene SLAT (denormalised, as the shape decoder takes them)
    condition    the 64^3 voxels the window's mesh crop passes through (as GT conditions: the dataset's voxels are
                 its mesh's), each with the P2 head's averaged softmax row of the same or nearest occupied SS voxel
                 (generate_scene's seg rows, 18 unified nonempty classes; none within 2 voxels: uniform), empty
                 elsewhere, summed into the 14 merged classes (segment_scene cond_support)
    blending     as experiments/mesh_segmentation/infer_continuous.py (probability_blend): each window labels
                 the faces whose centroid lies in it; the per-query softmax is weighted by the window's
                 boundary taper (smoothstep over taper_m from each window side), the query's support coverage,
                 and summed over windows; a face takes the argmax of its normalised sum (-1: no window
                 supported any of its queries)

mix3_v2 checkpoints (TRELLIS.2 branch mesh-seg-mix3v2, configs/semantic/query_decoder_mix3_v2.yaml) have no label
adapter: the classifier, the condition and the output all use label set B (11 classes, 0 = empty), and the seg rows
are the mix3_v2 store's 10 nonempty B classes (P2-2 head on mix3_v2). The rows' width must match the checkpoint
(S - 1 source classes): a v1 store's 18-class rows with a B checkpoint, or the reverse, is an error.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import itertools
import os
import time
import types
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_MESH_SEG = None  # release: the weights come from planopolis.weights.Weights.face_semantic
DEFAULT_CKPT = "best.pt"
# segment_scene batching: windows per decoder call, face-query points per classifier call (the checkpoint's
# query_chunk_size is 4096; 524288 gives the same logits ~8x faster at ~2 GB more peak memory, see segment_scene)
DEFAULT_BATCH_SIZE = 4
DEFAULT_QUERY_CHUNK = 524288


def mesh_seg_batching(batch_size: Optional[int] = None, query_chunk: Optional[int] = None) -> dict:
    """CLI values -> segment_scene kwargs: None = the defaults above, query_chunk 0 = the checkpoint's chunk size."""
    return {"batch_size": DEFAULT_BATCH_SIZE if batch_size is None else max(int(batch_size), 1),
            "query_chunk": DEFAULT_QUERY_CHUNK if query_chunk is None else (int(query_chunk) or None)}


# ---------------------------------------------------------------------------------------------
# Vendored model parts (jinhk TRELLIS.2: trellis2/...)
# ---------------------------------------------------------------------------------------------

class SemanticLabelAdapter:
    """Merged-class views of the 19 source classes (trellis2/datasets/semantic_label_adapter.py)."""

    def __init__(self, source_class_names, aliases):
        self.source_names = list(source_class_names)
        self.aliases = dict(aliases)
        self.class_names = [n for n in self.source_names if n not in self.aliases]
        self.mapping = [self.class_names.index(self.aliases.get(n, n)) for n in self.source_names]
        self.groups = [[i for i, t in enumerate(self.mapping) if t == c] for c in range(len(self.class_names))]
        self.representatives = [self.source_names.index(n) for n in self.class_names]

    def probabilities(self, values: torch.Tensor, axis: int = -1) -> torch.Tensor:
        """Source -> merged probabilities: sums over each group."""
        shape = list(values.shape)
        shape[axis] = len(self.class_names)
        return values.new_zeros(shape).index_add(axis, torch.tensor(self.mapping, device=values.device), values)

    def canonical_probabilities(self, values: torch.Tensor, axis: int = 1) -> torch.Tensor:
        """Merged probabilities into their representative source channels (the conditioner's input)."""
        shape = list(values.shape)
        shape[axis] = len(self.source_names)
        return values.new_zeros(shape).index_copy(axis, torch.tensor(self.representatives, device=values.device), values)

    def logits(self, values: torch.Tensor) -> torch.Tensor:
        return torch.stack([values[..., g[0]] if len(g) == 1 else torch.logsumexp(values[..., g], -1) for g in self.groups], -1)


class SparseFeatureSampler:
    """Trilinear queries of a sparse feature grid with masks for absent support (trellis2/modules/sparse/query.py)."""

    def __init__(self, coords: torch.Tensor, resolution: int, min_weight: float = 1e-6):
        self.coords = coords
        self.resolution = int(resolution)
        self.min_weight = min_weight
        self.offsets = torch.tensor(list(itertools.product((0, 1), repeat=3)), device=coords.device)
        self.keys, self.order = torch.sort(self._key(coords[:, 1:].long()))

    def _key(self, xyz):
        return (xyz[..., 0] * self.resolution + xyz[..., 1]) * self.resolution + xyz[..., 2]

    def __call__(self, features: torch.Tensor, points: torch.Tensor):
        grid = (points + 0.5) * self.resolution - 0.5
        base = grid.floor().long()
        fraction = grid - base.to(grid.dtype)
        corners = base[:, None] + self.offsets[None]
        keys = self._key(corners)
        indices = torch.searchsorted(self.keys, keys).clamp_max(len(self.keys) - 1)
        valid = ((corners >= 0) & (corners < self.resolution)).all(-1) & (self.keys[indices] == keys)
        weights = torch.where(self.offsets[None].bool(), fraction[:, None], 1 - fraction[:, None]).prod(-1) * valid
        coverage = weights.sum(-1)
        supported = coverage > self.min_weight
        sampled = (features[self.order[indices]] * weights[..., None]).sum(1) / coverage[:, None].clamp_min(self.min_weight)
        sampled = torch.where(supported[:, None], sampled, torch.zeros_like(sampled))
        return sampled, supported, coverage


class VoxelProbabilityConditioner(nn.Module):
    """64^3 class probabilities -> additive features at every decoder stage (trellis2/models/sc_vaes/voxel_conditioning.py)."""

    def __init__(self, num_classes, stage_channels, resolution=64, embedding_channels=64, fusion="add",
                 zero_init=True, drop_probability=0.0, detach_input=True, stages="all"):
        super().__init__()
        assert fusion == "add", f"only fusion 'add' is vendored (checkpoint: {fusion})"
        self.num_classes = num_classes
        self.resolution = resolution
        self.stage_channels = list(stage_channels)
        self.stages = set(range(len(stage_channels))) if stages == "all" else set(stages)
        self.embed = nn.Sequential(nn.Conv3d(num_classes, embedding_channels, 1), nn.SiLU(), nn.Conv3d(embedding_channels, embedding_channels, 1))
        self.projections = nn.ModuleDict({str(i): nn.Linear(embedding_channels, stage_channels[i]) for i in sorted(self.stages)})

    def prepare(self, p: torch.Tensor, output_resolution: int) -> Callable:
        """p [B, K, res^3]: one condition per batch item (window); a voxel with batch index b reads p[b]."""
        p = p.float()
        assert tuple(p.shape[1:]) == (self.num_classes,) + (self.resolution,) * 3, f"condition {tuple(p.shape)}"
        assert torch.allclose(p.sum(1), torch.ones_like(p[:, 0]), atol=2e-3), "condition rows must be probabilities"
        embedded = {}

        def inject(stage, h):
            if stage not in self.stages:
                return h
            grid_resolution = output_resolution // (2 ** (len(self.stage_channels) - 1 - stage))
            level = min(self.resolution, grid_resolution)
            if level not in embedded:
                embedded[level] = self.embed(F.adaptive_avg_pool3d(p, level) if level < self.resolution else p)
            e = embedded[level]
            b = h.coords[:, 0].long()
            if grid_resolution == level:
                xyz = h.coords[:, 1:].long()
                local = e.permute(0, 2, 3, 4, 1)[b, xyz[:, 0], xyz[:, 1], xyz[:, 2]]
            else:
                xyz = (h.coords[:, 1:].float() + 0.5) / grid_resolution - 0.5
                grid = xyz[:, [2, 1, 0]] * 2
                local = torch.empty(len(xyz), e.shape[1], device=e.device, dtype=e.dtype)
                for i in range(e.shape[0]):  # one grid_sample per batch item (window)
                    m = torch.nonzero(b == i)[:, 0]
                    if len(m):
                        local[m] = F.grid_sample(e[i : i + 1], grid[m].reshape(1, 1, 1, -1, 3), mode="bilinear",
                                                 padding_mode="border", align_corners=False)[0, :, 0, 0].T
            original = h.feats.float()
            return h.replace((original + self.projections[str(stage)](local)).to(h.dtype))

        return inject


def _guided_decoder_class():
    from ..models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder

    class GuidedSparseUnetVaeDecoder(SparseUnetVaeDecoder):
        """SparseUnetVaeDecoder.forward of jinhk's fork: upsampling along given voxel maps, per-stage conditioning."""

        def forward(self, x, guide_upsample_maps, stage_conditioner=None):
            assert not self.pred_subdiv and len(guide_upsample_maps) == len(self.blocks) - 1
            h = self.from_latent(x).type(self.dtype)
            for i, res in enumerate(self.blocks):
                if stage_conditioner is not None:
                    h = stage_conditioner(i, h)
                for j, block in enumerate(res):
                    if i < len(self.blocks) - 1 and j == len(res) - 1:
                        m = guide_upsample_maps[i]
                        if not torch.equal(h.coords, m["parent_coords"]):
                            raise RuntimeError(f"guided decoder: parent support / order differs at stage {i}")
                        h.register_spatial_cache("channel2spatial_2", (m["child_coords"], m["parent_indices"], m["child_indices"]))
                        h = block(h)
                    else:
                        h = block(h)
            h = h.type(x.dtype)
            return h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))

    return GuidedSparseUnetVaeDecoder


class QuerySegmenter(nn.Module):
    """Inference copy of QuerySegmentationDecoder (trellis2/models/sc_vaes/query_segmentation.py)."""

    def __init__(self, decoder_args, num_classes, resolution=512, feature_channels=64, hidden_channels=(128, 128),
                 use_position=True, use_normal=True, absolute_normal=True, min_support_weight=1e-6,
                 query_chunk_size=32768, conditioning=None, label_adapter=None, **_ignored):
        super().__init__()
        from ..modules import sparse as sp

        self.adapter = SemanticLabelAdapter(**label_adapter) if label_adapter else None
        internal = len(self.adapter.source_names) if self.adapter else num_classes
        assert not self.adapter or len(self.adapter.class_names) == num_classes
        args = deepcopy(decoder_args)
        for k in ("resolution", "voxel_margin", "out_channels", "pred_subdiv"):
            args.pop(k, None)
        args["use_fp16"] = False
        self.backbone = _guided_decoder_class()(out_channels=args["model_channels"][-1], pred_subdiv=False, **args)
        self.backbone.output_layer = nn.Identity()
        channels = args["model_channels"][-1]
        self.n_stages = len(args["model_channels"])
        self.projection = nn.Identity() if channels == feature_channels else sp.SparseLinear(channels, feature_channels)
        self.conditioner = None
        if conditioning and conditioning.get("enabled", False):
            opts = {k: v for k, v in conditioning.items() if k not in ("enabled", "source", "validation_source", "prediction_dir")}
            self.conditioner = VoxelProbabilityConditioner(internal, args["model_channels"], **opts)
        layers, width = [nn.LayerNorm(feature_channels + 3 * use_position + 3 * use_normal)], feature_channels + 3 * use_position + 3 * use_normal
        for hidden in hidden_channels:
            layers += [nn.Linear(width, hidden), nn.GELU(), nn.Dropout(0.0)]
            width = hidden
        layers.append(nn.Linear(width, internal))
        self.classifier = nn.Sequential(*layers)
        self.num_classes = num_classes
        self.resolution = resolution
        self.use_position, self.use_normal, self.absolute_normal = use_position, use_normal, absolute_normal
        self.min_support_weight = min_support_weight
        self.query_chunk_size = query_chunk_size

    @property
    def latent_resolution(self) -> int:
        return self.resolution // 2 ** (self.n_stages - 1)

    def decode_features(self, latent, maps, cell_coords, condition=None):
        inject = None
        if self.conditioner is not None:
            assert condition is not None, "the checkpoint is conditioned: give a 64^3 probability volume"
            if self.adapter is not None:
                condition = self.adapter.canonical_probabilities(condition, axis=1)
            inject = self.conditioner.prepare(condition, self.resolution)
        field = self.backbone(latent, guide_upsample_maps=maps, stage_conditioner=inject)
        if not torch.equal(field.coords, cell_coords):
            raise RuntimeError("semantic field differs from the supplied voxel support / order")
        return self.projection(field)

    def query(self, field, positions, normals, sampler=None):
        sampler = sampler or SparseFeatureSampler(field.coords, self.resolution, self.min_support_weight)
        feats = field.feats.float()
        logits, masks, coverage = [], [], []
        for a in range(0, len(positions), self.query_chunk_size):
            pos = positions[a : a + self.query_chunk_size]
            sampled, valid, weight = sampler(feats, pos)
            inputs = [sampled]
            if self.use_position:
                inputs.append(pos.float())
            if self.use_normal:
                n = F.normalize(normals[a : a + self.query_chunk_size].float(), dim=-1)
                inputs.append(n.abs() if self.absolute_normal else n)
            out = self.classifier(torch.cat(inputs, -1))
            logits.append(self.adapter.logits(out) if self.adapter is not None else out)
            masks.append(valid)
            coverage.append(weight)
        return torch.cat(logits), torch.cat(masks), torch.cat(coverage)


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

class MeshSegModel:
    """A trained mesh segmentation run: model + class names / colours. path: RUN_DIR[:CKPT] or a .pt file."""

    def __init__(self, path: str = DEFAULT_MESH_SEG, device="cuda"):
        import json

        if path.endswith(".pt"):
            ckpt = path
            run = os.path.dirname(os.path.dirname(path))
        else:
            run, _, name = path.partition(":")
            ckpt = os.path.join(run, "checkpoints", name or DEFAULT_CKPT)
            if name.isdigit():
                ckpt = os.path.join(run, "checkpoints", f"step_{int(name):08d}.pt")
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.ckpt, self.step = os.path.realpath(ckpt), int(c.get("step", -1))
        self.class_names = list(c["class_names"])
        schema_path = os.path.join(run, "label_schema.json")
        schema = json.load(open(schema_path)) if os.path.exists(schema_path) else {}
        if schema.get("class_names") == self.class_names and "class_colors" in schema:
            self.class_colors = np.asarray(schema["class_colors"], np.uint8)
        else:
            self.class_colors = np.random.default_rng(1337).integers(40, 230, size=(len(self.class_names), 3), dtype=np.uint8)
        cfg = deepcopy(c["model_config"])
        self.model = QuerySegmenter(**cfg)
        self.model.load_state_dict(c["state_dict"], strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.best_metric = c.get("best_metric")
        self.model_config = cfg
        del c
        a = self.model.adapter
        # label-adapted (v1: 19 unified source classes -> 14 merged) or plain (mix3_v2: B classes as is)
        self.source_names = list(a.source_names) if a is not None else list(self.class_names)
        assert self.source_names[0] == "empty", f"class 0 must be empty: {self.source_names}"

    def describe(self) -> dict:
        return {"checkpoint": self.ckpt, "step": self.step, "val_miou": self.best_metric, "classes": self.class_names,
                "class_colors": self.class_colors.tolist()}


# ---------------------------------------------------------------------------------------------
# Scene inference
# ---------------------------------------------------------------------------------------------

def support_hierarchy(cells: np.ndarray, latent: np.ndarray, resolution: int, stages: int):
    """
    The voxel hierarchy from fine support cells [N, 3] (at `resolution`) up to the latent tokens [M, 3] (at
    resolution / 2^stages), as experiments/mesh_segmentation/cached_shape_latents.gt_hierarchy_from_cells (same
    x + 2y + 4z child convention), but tolerant: fine cells under no latent token are dropped, and latent tokens
    without fine cells stay (they have no children). -> (cell_coords [N', 4] int32 torch (batch 0, the order of
    the field the decoder returns), maps (coarse -> fine, the decoder's guide_upsample_maps), n_dropped)
    """
    R0 = resolution >> stages
    key = lambda a, R: (a[:, 0].astype(np.int64) * R + a[:, 1]) * R + a[:, 2]
    lk = key(latent, R0)
    order = np.argsort(lk)
    sk = lk[order]
    rk = key(cells >> stages, R0)
    pos = np.searchsorted(sk, rk).clip(max=len(sk) - 1)
    ok = sk[pos] == rk
    current = np.column_stack([np.zeros(int(ok.sum()), np.int32), cells[ok].astype(np.int32)])
    fine = current
    maps, res = [], resolution
    for _ in range(stages):
        pr = res // 2
        pxyz = current[:, 1:] // 2
        codes = key(pxyz, pr)
        unique, parent_idx = np.unique(codes, return_inverse=True)
        parent = np.column_stack([np.zeros(len(unique), np.int64), unique // pr**2, unique // pr % pr, unique % pr]).astype(np.int32)
        sub = current[:, 1:] % 2
        maps.append({"parent_coords": parent, "child_coords": current, "parent_indices": parent_idx.astype(np.int64),
                     "child_indices": (sub[:, 0] + 2 * sub[:, 1] + 4 * sub[:, 2]).astype(np.int64)})
        current, res = parent, pr
    # roots: the latent tokens in the latent's order
    root_idx = order[np.searchsorted(sk, key(current[:, 1:], R0))]
    maps[-1]["parent_coords"] = np.column_stack([np.zeros(len(latent), np.int32), latent.astype(np.int32)])
    maps[-1]["parent_indices"] = root_idx[maps[-1]["parent_indices"]]
    t = lambda m: {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in m.items()}
    return torch.from_numpy(fine), [t(m) for m in reversed(maps)], int((~ok).sum())


def condition_volume(occ_local: np.ndarray, rows: Optional[np.ndarray], n_source: int,
                     adapter: Optional[SemanticLabelAdapter] = None, res: int = 64) -> torch.Tensor:
    """
    [1, K, res^3] class probabilities of a window: empty outside the occupancy; occupied voxels
    (occ_local [N, 3], window-local SS voxels) take rows [N, S - 1] (S = n_source source classes incl. empty: the
    nonempty class probabilities, the P2 softmax mean), rows that sum to 0 (or rows None) a uniform nonempty
    distribution, as the GT conditions. With a label adapter (v1) they are summed into its K merged classes;
    without one (mix3_v2, B) K = S.
    """
    S = n_source
    q = np.zeros((len(occ_local), S), np.float32)
    if rows is not None:
        assert rows.shape[1] == S - 1, f"seg rows have {rows.shape[1]} classes, the mesh seg checkpoint takes {S - 1} nonempty"
        q[:, 1:] = rows
    s = q.sum(1, keepdims=True)
    q = np.where(s > 0, q / np.maximum(s, 1e-12), np.concatenate([np.zeros((1, 1)), np.full((1, S - 1), 1 / (S - 1))], 1).astype(np.float32))
    m = adapter.probabilities(torch.from_numpy(q), axis=1) if adapter is not None else torch.from_numpy(q)
    dense = torch.zeros(1, m.shape[1], res, res, res)
    dense[:, 0] = 1
    c = torch.from_numpy(occ_local.astype(np.int64))
    dense[0, :, c[:, 0], c[:, 1], c[:, 2]] = m.T
    return dense


def rows_on_mesh_voxels(mesh_vox: np.ndarray, occ_local: np.ndarray, rows: Optional[np.ndarray], max_dist: float = 2.0):
    """
    Class rows for the 64^3 voxels the mesh passes through (mesh_vox [K, 3], window-local): the row of the same
    occupied voxel, else of the nearest occupied voxel within max_dist voxels, else zeros (uniform in
    condition_volume). -> (rows [K, C], n_same, n_nearest, n_uniform)
    """
    from scipy.spatial import cKDTree

    C = rows.shape[1] if rows is not None else 0
    out = np.zeros((len(mesh_vox), C), np.float32)
    if not len(occ_local) or not len(mesh_vox):
        return out, 0, 0, len(mesh_vox)
    d, i = cKDTree(occ_local).query(mesh_vox, distance_upper_bound=max_dist + 1e-6)
    ok = np.isfinite(d)
    if rows is not None:
        out[ok] = rows[i[ok]]
    same = int((d == 0).sum())
    return out, same, int(ok.sum()) - same, int((~ok).sum())


def face_query_points(vertices: torch.Tensor, faces: torch.Tensor, queries: int = 4):
    """4 fixed barycentric points per face (trellis2/datasets/mesh_surface_queries.py) and the face normals."""
    tri = vertices[faces.long()]
    bary = vertices.new_tensor([[1 / 3] * 3, [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])[:queries]
    pos = torch.einsum("sk,fkj->fsj", bary, tri)
    nrm = F.normalize(torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
    return pos, nrm


def taper_weights(points: torch.Tensor, lo: torch.Tensor, extent: float, ramp: float) -> torch.Tensor:
    """Smoothstep from each window side over `ramp` (experiments/mesh_segmentation/scene_geometry.py)."""
    d = torch.minimum(points - lo, lo + extent - points)
    t = (d / ramp).clamp(0, 1) if ramp > 0 else torch.ones_like(d)
    return (t * t * (3 - 2 * t)).prod(-1).clamp_min(1e-5)


@torch.no_grad()
def segment_scene(
    seg: MeshSegModel,
    meshes: Sequence[Tuple[np.ndarray, np.ndarray]],
    window_lo_m: Sequence[Sequence[float]],
    extent_m: float,
    slat_coords: np.ndarray,
    slat_feats: np.ndarray,
    G: int,
    occ_coords: np.ndarray,
    occ_rows: Optional[np.ndarray],
    support_mesh: int = 0,
    taper_m: float = 10.0,
    queries: int = 4,
    cond_support: str = "mesh",
    cond_max_dist: float = 2.0,
    log: Callable = print,
    batch_size: int = DEFAULT_BATCH_SIZE,
    query_chunk: Optional[int] = DEFAULT_QUERY_CHUNK,
) -> Tuple[List[Dict[str, np.ndarray]], dict]:
    """
    Per-face labels of scene meshes (all in metres from the scene grid's lo corner, as decode_scene_mesh).
        meshes        [(vertices [V, 3], faces [F, 3])]: meshes to label; meshes[support_mesh] (the full decoded
                      mesh) gives each window's voxel support, the others (e.g. the decimated export) are only queried
        window_lo_m   each window's lo corner (m from the grid lo); windows are extent_m cubes
        slat_coords   [N, 3] scene SLAT voxels (units extent_m / G from the grid lo), slat_feats [N, 32] denormalised
        occ_coords    [M, 3] scene SS voxels (64^3 per window, units extent_m / 64, from the grid lo),
        occ_rows      [M, S - 1] the voxels' nonempty class probabilities in the checkpoint's source classes (v1: 18
                      unified, mix3_v2: 10 B) (None / zero rows: uniform)
        cond_support  the nonempty voxels of each window's 64^3 condition: "mesh" (default) the voxels the support
                      mesh passes through, as the GT conditions (the dataset's voxels are its mesh's), with the
                      row of the same / nearest (<= cond_max_dist voxels) occupied voxel; "occupancy" the scene's
                      SS occupancy as is (decoded surfaces just outside it then sit in "empty" voxels, which the
                      model never saw in training: a CARLA scene put 4.5% of its area there, labelled bridge)
        batch_size    windows per decoder call (one SparseTensor, batch index = position in the group); the CPU
                      preparation of the next group (voxelisation, hierarchy, condition) runs on a background thread
        query_chunk   face-query points per classifier call (None: the checkpoint's query_chunk_size, 4096 for the
                      default model; 524288 gives the same logits ~8x faster at ~2 GB more peak memory)
    -> ([{"face_labels" [F] int16 (-1: unsupported), "face_probs" [F, K] float16, "face_weight" [F] float32}],
        info)
    """
    import o_voxel
    from ..modules.sparse import SparseTensor

    model, dev = seg.model, seg.device
    R, R0 = model.resolution, model.latent_resolution
    assert G == R0, f"the mesh seg model takes {R0}^3 latents per window, the scene SLAT has {G}^3"
    stages = model.n_stages - 1
    S = 64  # SS voxels per window side (condition grid)
    K = model.num_classes
    n_src = len(seg.source_names)  # condition classes incl. empty (v1 19 unified, mix3_v2 11 B)
    if occ_rows is not None and np.asarray(occ_rows).shape[1] != n_src - 1:
        raise ValueError(f"seg rows have {np.asarray(occ_rows).shape[1]} classes, the mesh seg checkpoint takes {n_src - 1} nonempty "
                         f"({seg.source_names[1:]}); use a checkpoint trained on the same store / label set as the P2 head")
    occ_vox_m = extent_m / S
    vm = [(torch.as_tensor(v, dtype=torch.float32), torch.as_tensor(np.asarray(f), dtype=torch.int64)) for v, f in meshes]
    acc = [torch.zeros(len(f), K, dtype=torch.float32) for _, f in vm]
    wsum = [torch.zeros(len(f), dtype=torch.float32) for _, f in vm]
    cents = [v[f].mean(1) for v, f in vm]
    sv_, sf_ = vm[support_mesh]
    slat_c = np.asarray(slat_coords)
    slat_f = np.asarray(slat_feats, np.float32)
    occ_c = np.asarray(occ_coords)
    batch_size = max(int(batch_size or 1), 1)
    chunk_ckpt = model.query_chunk_size
    chunk = int(query_chunk) if query_chunk else chunk_ckpt

    def prepare(k: int) -> dict:
        """CPU part of window k: its SLAT tokens, voxel support hierarchy (batch index 0) and 64^3 condition."""
        t0 = time.time()
        lo = window_lo_m[k]
        lo_t = torch.tensor(lo, dtype=torch.float32)
        # latent tokens of the window
        lo_tok = np.rint(np.asarray(lo) / (extent_m / G)).astype(np.int64)
        inside = ((slat_c >= lo_tok) & (slat_c < lo_tok + G)).all(1)
        if not inside.any():
            return {"window": k, "skipped": "no SLAT tokens"}
        lat_xyz = (slat_c[inside] - lo_tok).astype(np.int32)
        # voxel support: the window's crop of the support mesh, voxelised at R^3 in window coordinates
        fsel = ((cents[support_mesh] >= lo_t) & (cents[support_mesh] < lo_t + extent_m)).all(1)
        fw = sf_[fsel]
        if not len(fw):
            return {"window": k, "skipped": "no faces"}
        used, fl = torch.unique(fw, return_inverse=True)
        vloc = ((sv_[used] - lo_t) / extent_m - 0.5).clamp(-0.5, 0.5 - 1e-6)
        cells, _, _ = o_voxel.convert.mesh_to_flexible_dual_grid(
            vloc, fl.int(), grid_size=R, aabb=[[-0.5] * 3, [0.5] * 3], face_weight=1.0, boundary_weight=0.2, regularization_weight=0.01,
        )
        cells = cells.cpu().numpy().astype(np.int32)
        t_vox = time.time() - t0
        cell_coords, maps, n_drop = support_hierarchy(cells, lat_xyz, R, stages)
        # condition: the window's 64^3 occupancy + class rows
        lo_occ = np.rint(np.asarray(lo) / occ_vox_m).astype(np.int64)
        oin = ((occ_c >= lo_occ) & (occ_c < lo_occ + S)).all(1)
        occ_rows_w = None if occ_rows is None else np.asarray(occ_rows[oin], np.float32)
        cond_stats = {}
        if cond_support == "mesh":
            mesh_vox = np.unique(cells // (R // S), axis=0)
            rows_w, n_same, n_near, n_uni = rows_on_mesh_voxels(mesh_vox, occ_c[oin] - lo_occ, occ_rows_w, cond_max_dist)
            cond = condition_volume(mesh_vox, rows_w if occ_rows is not None else None, n_src, model.adapter, S)
            cond_stats = {"cond_voxels": len(mesh_vox), "cond_in_occ": n_same, "cond_nearest": n_near, "cond_uniform": n_uni}
        else:
            cond = condition_volume(occ_c[oin] - lo_occ, occ_rows_w, n_src, model.adapter, S)
        return {"window": k, "lo": lo_t, "lat_xyz": lat_xyz, "lat_feats": slat_f[inside], "cells": cell_coords, "maps": maps, "cond": cond,
                "info": {"window": k, "tokens": int(inside.sum()), "faces": int(fsel.sum()), "cells": len(cell_coords), "cells_dropped": n_drop,
                         "occupied": int(oin.sum()), **cond_stats, "voxelise_s": round(t_vox, 1), "prep_s": round(time.time() - t0, 1)}}

    def with_batch(c: torch.Tensor, b: int) -> torch.Tensor:
        c = c.to(torch.int32).clone()
        c[:, 0] = b
        return c

    def batch_inputs(ws: List[dict]):
        """One decoder input for the windows ws (batch index = position in ws, items contiguous in this order):
        latent tokens, guide maps (parent indices offset by the earlier windows' parent counts per level),
        fine cells (= the order of the field the decoder returns) and the [B, K, 64^3] conditions."""
        latent = SparseTensor(
            feats=torch.from_numpy(np.concatenate([w["lat_feats"] for w in ws])).to(dev),
            coords=torch.cat([with_batch(torch.from_numpy(np.column_stack([np.zeros(len(w["lat_xyz"]), np.int32), w["lat_xyz"]])), b)
                              for b, w in enumerate(ws)]).to(dev),
        )
        maps = []
        for lvl in range(len(ws[0]["maps"])):
            ms = [w["maps"][lvl] for w in ws]
            off = np.cumsum([0] + [len(m["parent_coords"]) for m in ms[:-1]])
            maps.append({
                "parent_coords": torch.cat([with_batch(m["parent_coords"], b) for b, m in enumerate(ms)]).to(dev),
                "child_coords": torch.cat([with_batch(m["child_coords"], b) for b, m in enumerate(ms)]).to(dev),
                "parent_indices": torch.cat([m["parent_indices"] + int(o) for m, o in zip(ms, off)]).to(dev),
                "child_indices": torch.cat([m["child_indices"] for m in ms]).to(dev),
            })
        cells = torch.cat([with_batch(w["cells"], b) for b, w in enumerate(ws)]).to(dev)
        return latent, maps, cells, torch.cat([w["cond"] for w in ws]).to(dev)

    groups = [list(range(a, min(a + batch_size, len(window_lo_m)))) for a in range(0, len(window_lo_m), batch_size)]
    win_info = {}
    t_all = time.time()
    model.query_chunk_size = chunk
    try:
        # the CPU preparation of group g + 1 overlaps the GPU work of group g
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(lambda ks: [prepare(k) for k in ks], groups[0]) if groups else None
            for g, ks in enumerate(groups):
                t0 = time.time()
                preps = fut.result()
                t_wait = time.time() - t0
                if g + 1 < len(groups):
                    fut = pool.submit(lambda ks: [prepare(k) for k in ks], groups[g + 1])
                ws = []
                for w in preps:
                    if "skipped" in w:
                        win_info[w["window"]] = w
                    else:
                        ws.append(w)
                if not ws:
                    continue
                latent, maps, cells, cond = batch_inputs(ws)
                field = model.decode_features(latent, maps, cells, cond)
                del latent, maps, cond
                t_dec = time.time() - t0 - t_wait
                bounds = np.cumsum([0] + [len(w["cells"]) for w in ws])
                for b, w in enumerate(ws):
                    t1 = time.time()
                    lo_t = w["lo"]
                    # the window's part of the batched field (its rows are contiguous, in its cells' order)
                    part = types.SimpleNamespace(feats=field.feats[bounds[b] : bounds[b + 1]], coords=cells[bounds[b] : bounds[b + 1]])
                    sampler = SparseFeatureSampler(part.coords, R, model.min_support_weight)
                    n_q = 0
                    for i, (v, f) in enumerate(vm):
                        sel = torch.nonzero(((cents[i] >= lo_t) & (cents[i] < lo_t + extent_m)).all(1))[:, 0]
                        if not len(sel):
                            continue
                        for a in range(0, len(sel), 1_000_000):
                            ids = sel[a : a + 1_000_000]
                            pos, nrm = face_query_points(v, f[ids], queries)
                            pos = pos.to(dev)
                            p = ((pos - lo_t.to(dev)) / extent_m - 0.5)
                            logits, ok, cov = model.query(part, p.reshape(-1, 3), nrm.to(dev)[:, None].expand(-1, queries, -1).reshape(-1, 3), sampler)
                            wt = (taper_weights(pos, lo_t.to(dev), extent_m, taper_m).reshape(-1) * ok * cov).reshape(-1, queries)
                            prob = logits.float().softmax(-1).reshape(-1, queries, K)
                            acc[i][ids] += (prob * wt[..., None]).sum(1).cpu()
                            wsum[i][ids] += wt.sum(1).cpu()
                            n_q += len(ids) * queries
                    del sampler, part
                    inf = {**w["info"], "queries": n_q, "batch": g, "batch_windows": len(ws), "decode_s": round(t_dec / len(ws), 2),
                           "query_s": round(time.time() - t1, 1), "wait_prep_s": round(t_wait / len(ws), 1)}
                    win_info[w["window"]] = inf
                    dropped = f" ({inf['cells_dropped']:,} off the tokens dropped)" if inf["cells_dropped"] else ""
                    log(f"  [mesh seg] window {w['window'] + 1}/{len(window_lo_m)} (batch {g + 1}/{len(groups)}): {inf['tokens']} tokens, "
                        f"{inf['faces']:,} faces -> {inf['cells']:,} cells{dropped}"
                        + (f", condition {inf['cond_voxels']:,} mesh voxels ({inf['cond_nearest']:,} off the occupancy, "
                           f"{inf['cond_uniform']:,} uniform)" if "cond_voxels" in inf else "")
                        + f", {n_q:,} queries (query {inf['query_s']:.0f} s, decode {inf['decode_s']:.1f} s, waited {inf['wait_prep_s']:.0f} s "
                          f"for the CPU prep of {inf['prep_s']:.0f} s)")
                del field, cells
                torch.cuda.empty_cache()
    finally:
        model.query_chunk_size = chunk_ckpt
    win_info = [win_info[k] for k in sorted(win_info)]
    out = []
    for i in range(len(vm)):
        has = wsum[i] > 0
        p = torch.where(has[:, None], acc[i] / wsum[i].clamp_min(1e-20)[:, None], torch.zeros_like(acc[i]))
        lab = torch.where(has, p.argmax(1), torch.full_like(has, -1, dtype=torch.long))
        out.append({"face_labels": lab.numpy().astype(np.int16), "face_probs": p.numpy().astype(np.float16), "face_weight": wsum[i].numpy()})
    info = {"windows": win_info, "taper_m": taper_m, "queries_per_face": queries, "cond_support": cond_support,
            "cond_max_dist": cond_max_dist, "batch_size": batch_size, "query_chunk": chunk, "s": round(time.time() - t_all, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)}
    log(f"  [mesh seg] {len(window_lo_m)} windows in {info['s']:.0f} s ({batch_size} windows per decoder call, "
        f"{chunk:,} points per query call), peak GPU memory {info['peak_gpu_gb']} GB")
    return out, info


def label_stats(labels: np.ndarray, vertices: np.ndarray, faces: np.ndarray, class_names: Sequence[str]) -> dict:
    """Face count and area share per class (and unsupported)."""
    tri = np.asarray(vertices, np.float64)[np.asarray(faces)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    tot = max(area.sum(), 1e-12)
    out = {}
    for c, name in [(-1, "unsupported")] + list(enumerate(class_names)):
        m = labels == c
        if m.any():
            out[name] = {"faces": int(m.sum()), "area_frac": round(float(area[m].sum() / tot), 5)}
    return out


def save_labelled_mesh(path: str, vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray, colors: np.ndarray, y_up: bool = False) -> None:
    """PLY with per-face class colours (unsupported faces grey)."""
    import trimesh

    v = np.asarray(vertices, np.float64)
    if y_up:
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    col = np.full((len(faces), 4), 255, np.uint8)
    col[:, :3] = 90
    ok = labels >= 0
    col[ok, :3] = colors[labels[ok]]
    trimesh.Trimesh(v, np.asarray(faces, np.int64), face_colors=col, process=False).export(path)


def seg_face_colors(labels: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """[F, 3] in 0-1 for render_scene_views (unsupported: gray)."""
    col = np.full((len(labels), 3), 0.35, np.float32)
    ok = labels >= 0
    col[ok] = colors[labels[ok]] / 255.0
    return col


PROBS_MAX_FACES = 2_000_000  # per-face probabilities are stored for meshes up to this size (a raw scene mesh: ~20M faces)


def write_outputs(out_dir: str, seg: MeshSegModel, names: Sequence[str], meshes, results, info: dict, shift, y_up: bool,
                  ply: Sequence[str] = ("mesh",), log: Callable = print) -> dict:
    """
    out_dir/<name>_seg.ply for the names in `ply` (per-face class colours, the frame of the mesh files) and
    out_dir/mesh_seg.npz: <name>_face_labels [F] int16 (index into class_names; -1 unsupported) for every mesh,
    <name>_face_probs [F, K] float16 for meshes up to PROBS_MAX_FACES faces, class_names, class_colors;
    out_dir/mesh_seg.json (the returned scene.json entry: model, windows, per-class face counts / area shares).
    """
    import json

    arrays = {"class_names": np.array(seg.class_names), "class_colors": seg.class_colors}
    entry = {**seg.describe(), **info, "meshes": {}}
    for name, (v, f), r in zip(names, meshes, results):
        if name in ply:
            save_labelled_mesh(os.path.join(out_dir, f"{name}_seg.ply"), np.asarray(v) + shift, f, r["face_labels"], seg.class_colors, y_up)
        arrays[f"{name}_face_labels"] = r["face_labels"]
        if len(f) <= PROBS_MAX_FACES:
            arrays[f"{name}_face_probs"] = r["face_probs"]
        st = label_stats(r["face_labels"], v, f, seg.class_names)
        entry["meshes"][name] = {"file": f"{name}_seg.ply" if name in ply else None, "faces": int(len(f)), "classes": st}
        top = sorted(((k, s["area_frac"]) for k, s in st.items()), key=lambda x: -x[1])[:6]
        log(f"  [mesh seg] {name}: {len(f):,} faces; area " + ", ".join(f"{k} {100 * a:.1f}%" for k, a in top))
    np.savez_compressed(os.path.join(out_dir, "mesh_seg.npz"), **arrays)
    json.dump(entry, open(os.path.join(out_dir, "mesh_seg.json"), "w"), indent=1)
    return entry
